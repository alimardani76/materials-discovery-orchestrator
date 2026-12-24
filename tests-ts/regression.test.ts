import http from "node:http";
import type { AddressInfo } from "node:net";
import assert from "node:assert/strict";
import test from "node:test";

import { createApp } from "../server.ts";
import { ScientificMemoryDB } from "../src/server/db.ts";
import { buildBlindExperimentRequest, toBlindCommand } from "../src/server/engine.ts";
import { DiscoveryOrchestrator } from "../src/server/graph.ts";
import { type LLMCallMeta, type LLMClient } from "../src/server/llm.ts";
import { getNiFeTestbedSpec } from "../src/server/providers/ni_fe_spec.ts";
import {
  HIDDEN_SCENARIOS,
  NiFeSimulatorProvider,
  NumericalIntegrationError,
  PHYSICAL_PARAMETER_RANGES,
  integrateCoupledStage,
  samplePhysicalEnvironment,
} from "../src/server/providers/simulator.ts";
import {
  LLMHypothesisGenerationJsonSchema,
  LLMPredictionMatrixJsonSchema,
  SchemaValidationError,
  createCampaignConfig,
  validateJsonSchema,
} from "../src/server/schemas.ts";
import { GeminiQuotaError, GeminiUsageLimiter } from "../src/server/security.ts";

class ValidHttpTestLLM implements LLMClient {
  readonly model_id = "test-llm";
  private readonly usageLimiter: GeminiUsageLimiter;
  private readonly campaignCallLimit?: number;
  private readonly db: ScientificMemoryDB;

  constructor(params: {
    db: ScientificMemoryDB;
    usageLimiter: GeminiUsageLimiter;
    campaignCallLimit?: number;
  }) {
    this.db = params.db;
    this.usageLimiter = params.usageLimiter;
    this.campaignCallLimit = params.campaignCallLimit;
  }

  async generateStructured<T>(params: {
    role: string;
    systemPrompt: string;
    userPrompt: string;
    schema: Record<string, unknown>;
    campaignId?: string | null;
    cycleNumber?: number;
  }): Promise<[T, LLMCallMeta]> {
    this.usageLimiter.checkAndConsume(params.campaignId, this.campaignCallLimit);
    const meta: LLMCallMeta = {
      model_id: this.model_id,
      prompt_hash: `h_${params.role}`,
      input_tokens: 10,
      output_tokens: 10,
      latency_ms: 1,
    };

    this.db.logLlmCall({
      campaign_id: params.campaignId ?? null,
      cycle_number: params.cycleNumber ?? 0,
      role: params.role,
      model_id: this.model_id,
      prompt_hash: meta.prompt_hash,
      input_tokens: 10,
      output_tokens: 10,
      latency_ms: 1,
      status: "ok",
    });

    if (params.role === "hypothesis_generation") {
      return [
        {
          hypotheses: [
            {
              hypothesis_id: "H1",
              statement: "Prep Fe drives activity",
              kind: "physical_mechanism",
              assumptions: ["Prep Fe remains active"],
              falsifiers: ["No O2 gain on Group C"],
              coexists_with: [],
              rationale: "Primary mechanism",
            },
            {
              hypothesis_id: "H2",
              statement: "Carryover confounder drives activity",
              kind: "artefact",
              assumptions: ["Working cell retains Fe"],
              falsifiers: ["Clean blank shows high O2"],
              coexists_with: [],
              rationale: "Confounder",
            },
          ],
          open_questions: [],
        } as T,
        meta,
      ];
    }

    if (params.role === "adversarial_critic") {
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

    if (params.role === "prediction_matrix") {
      return [
        {
          predictions: [
            {
              hypothesis_id: "H1",
              protocol_id: "P2_prep_fe_purified_o2",
              expected_outcome: "higher",
              reasoning: "Prep Fe boosts O2",
            },
            {
              hypothesis_id: "H2",
              protocol_id: "P2_prep_fe_purified_o2",
              expected_outcome: "unchanged",
              reasoning: "Clean prep has no carryover",
            },
          ],
          ambiguity_notes: [],
        } as T,
        meta,
      ];
    }

    throw new Error(`Unexpected role ${params.role}`);
  }
}

async function startTestServer(options?: Parameters<typeof createApp>[0]) {
  const created = createApp(options);
  const server = http.createServer(created.app);
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
  const addr = server.address() as AddressInfo;
  const baseUrl = `http://127.0.0.1:${addr.port}`;
  return {
    baseUrl,
    ...created,
    close: () => new Promise<void>((resolve, reject) => server.close((e) => (e ? reject(e) : resolve()))),
  };
}

test("server-side authentication protects campaign and benchmark endpoints and supports setup/login/logout", async () => {
  let envPasscode = "";
  const srv = await startTestServer({
    getEnvPasscode: () => envPasscode,
  });

  try {
    // 1) Initial auth status shows setup_required
    const st0 = await fetch(`${srv.baseUrl}/api/auth/status`);
    assert.equal(st0.status, 200);
    assert.deepEqual(await st0.json(), { authenticated: false, auth_mode: "setup_required" });

    // 2) All protected endpoints reject unauthenticated requests with 401
    for (const [method, endpoint] of [
      ["GET", "/api/status"],
      ["GET", "/api/campaigns"],
      ["POST", "/api/campaigns"],
      ["GET", "/api/campaigns/cmp_1"],
      ["GET", "/api/campaigns/cmp_1/export"],
      ["POST", "/api/campaigns/cmp_1/resume"],
      ["GET", "/api/benchmarks"],
      ["POST", "/api/benchmarks/run"],
    ] as const) {
      const res = await fetch(`${srv.baseUrl}${endpoint}`, {
        method,
        headers: { "Content-Type": "application/json" },
        body: method === "POST" ? "{}" : undefined,
      });
      assert.equal(res.status, 401, `${method} ${endpoint} must require auth`);
    }

    // 3) Reject short passcode on setup, then claim valid passcode
    const badSetup = await fetch(`${srv.baseUrl}/api/auth/setup`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ passcode: "short" }),
    });
    assert.equal(badSetup.status, 400);

    const setupRes = await fetch(`${srv.baseUrl}/api/auth/setup`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ passcode: "test-only-operator-pass" }),
    });
    assert.equal(setupRes.status, 200);
    const setupJson = await setupRes.json();
    assert.ok(typeof setupJson.token === "string" && setupJson.token.length > 10);
    assert.equal(setupJson.auth_mode, "claimed_passcode");

    // 4) Second setup attempt must fail with 409 conflict
    const dupSetup = await fetch(`${srv.baseUrl}/api/auth/setup`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ passcode: "another-passcode" }),
    });
    assert.equal(dupSetup.status, 409);

    // 5) Protected endpoint succeeds with valid Bearer token
    const authedBench = await fetch(`${srv.baseUrl}/api/benchmarks`, {
      headers: { Authorization: `Bearer ${setupJson.token}` },
    });
    assert.equal(authedBench.status, 200);

    // 6) Logout revokes token immediately
    const logoutRes = await fetch(`${srv.baseUrl}/api/auth/logout`, {
      method: "POST",
      headers: { Authorization: `Bearer ${setupJson.token}` },
    });
    assert.equal(logoutRes.status, 200);
    const afterLogout = await fetch(`${srv.baseUrl}/api/benchmarks`, {
      headers: { Authorization: `Bearer ${setupJson.token}` },
    });
    assert.equal(afterLogout.status, 401);

    // 7) Login fails with wrong passcode and succeeds with claimed passcode
    const badLogin = await fetch(`${srv.baseUrl}/api/auth/login`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ passcode: "wrong-passcode" }),
    });
    assert.equal(badLogin.status, 401);

    const goodLogin = await fetch(`${srv.baseUrl}/api/auth/login`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ passcode: "test-only-operator-pass" }),
    });
    assert.equal(goodLogin.status, 200);

    // 8) Env passcode overrides claimed passcode
    envPasscode = "override-env-pass";
    const oldPassLogin = await fetch(`${srv.baseUrl}/api/auth/login`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ passcode: "test-only-operator-pass" }),
    });
    assert.equal(oldPassLogin.status, 401);
    const envPassLogin = await fetch(`${srv.baseUrl}/api/auth/login`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ passcode: "override-env-pass" }),
    });
    assert.equal(envPassLogin.status, 200);
    assert.equal((await envPassLogin.json()).auth_mode, "env_passcode");
  } finally {
    await srv.close();
  }
});

test("endpoints enforce input bounds, bounded Gemini usage, auto-sample hidden environment, and hide parameters until termination", async () => {
  const usageLimiter = new GeminiUsageLimiter({
    maxCallsPerMinute: 4,
    maxCallsPerHour: 4,
    maxCallsPerCampaign: 4,
  });
  const capturedPrompts: string[] = [];
  const fixedSeed = 987654321;
  const srv = await startTestServer({
    getEnvPasscode: () => "test-passcode-123",
    usageLimiter,
    generateEnvironmentSeed: () => fixedSeed,
    createLlmClient: ({ db, usageLimiter: lim, campaignCallLimit }) => {
      const inner = new ValidHttpTestLLM({ db, usageLimiter: lim, campaignCallLimit });
      return {
        model_id: inner.model_id,
        async generateStructured<T>(params: {
          role: string;
          systemPrompt: string;
          userPrompt: string;
          schema: Record<string, unknown>;
          campaignId?: string | null;
          cycleNumber?: number;
        }): Promise<[T, LLMCallMeta]> {
          capturedPrompts.push(`${params.systemPrompt}\n${params.userPrompt}`);
          return inner.generateStructured<T>(params);
        },
      };
    },
  });

  try {
    const loginRes = await fetch(`${srv.baseUrl}/api/auth/login`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ passcode: "test-passcode-123" }),
    });
    const { token } = await loginRes.json();
    const authHeaders = {
      "Content-Type": "application/json",
      Authorization: `Bearer ${token}`,
    };

    // Scenario selection in normal discovery campaign creation is rejected with 400
    const manualScenarioAttempt = await fetch(`${srv.baseUrl}/api/campaigns`, {
      method: "POST",
      headers: authHeaders,
      body: JSON.stringify({
        scientific_question: "Test?",
        provider_type: "simulator",
        scenario_id: "S4_carryover_artefact",
      }),
    });
    assert.equal(manualScenarioAttempt.status, 400);

    // Out-of-bounds campaign budgets/cycles rejected with 400
    const badCycles = await fetch(`${srv.baseUrl}/api/campaigns`, {
      method: "POST",
      headers: authHeaders,
      body: JSON.stringify({
        scientific_question: "Test?",
        provider_type: "simulator",
        max_cycles: 50,
      }),
    });
    assert.equal(badCycles.status, 400);

    const badLit = await fetch(`${srv.baseUrl}/api/campaigns`, {
      method: "POST",
      headers: authHeaders,
      body: JSON.stringify({
        scientific_question: "Test?",
        provider_type: "simulator",
        literature_file: { name: "big.txt", content: "x".repeat(50_001) },
      }),
    });
    assert.equal(badLit.status, 400);

    // Out-of-bounds benchmark rejected with 400; benchmark endpoint retains scenarios
    const badBench = await fetch(`${srv.baseUrl}/api/benchmarks/run`, {
      method: "POST",
      headers: authHeaders,
      body: JSON.stringify({
        scenarios: ["S1_dominant_prep"],
        cost_budget: 999,
        time_budget_hr: 16,
      }),
    });
    assert.equal(badBench.status, 400);

    const benchMeta = await (await fetch(`${srv.baseUrl}/api/benchmarks`, { headers: authHeaders })).json();
    assert.deepEqual(benchMeta.benchmark_scenarios, Object.keys(HIDDEN_SCENARIOS));

    // Start valid active simulator campaign (auto-samples hidden environment, uses 3 LLM calls)
    const createRes = await fetch(`${srv.baseUrl}/api/campaigns`, {
      method: "POST",
      headers: authHeaders,
      body: JSON.stringify({
        scientific_question: "Does Fe carryover explain apparent activity?",
        provider_type: "simulator",
        cost_budget: 10,
        time_budget: 12,
        max_cycles: 3,
      }),
    });
    assert.equal(createRes.status, 200);
    const { campaign_id: cid } = await createRes.json();

    // Prompts sent to Gemini never contain the hidden seed, sampled parameters, or scenario names
    const expectedSampled = samplePhysicalEnvironment(fixedSeed);
    for (const promptText of capturedPrompts) {
      assert.equal(promptText.includes(String(fixedSeed)), false);
      assert.equal(promptText.includes(String(expectedSampled.parameters.k_up_L_mol_s)), false);
      for (const sid of Object.keys(HIDDEN_SCENARIOS)) {
        assert.equal(promptText.includes(sid), false);
      }
    }

    // Even with ?reveal=true, active campaign MUST NOT disclose hidden parameters, seed, or scenario
    const activeGet = await fetch(`${srv.baseUrl}/api/campaigns/${cid}?reveal=true`, {
      headers: authHeaders,
    });
    assert.equal(activeGet.status, 200);
    const activeData = await activeGet.json();
    const activeSerialized = JSON.stringify(activeData);
    assert.equal(activeData.campaign.status, "active");
    assert.equal(activeData.campaign.scenario_id, null);
    assert.equal(activeData.revealed_environment, null);
    assert.equal(activeData.revealed_scenario, null);
    assert.equal(activeSerialized.includes(String(fixedSeed)), false);
    assert.equal(activeSerialized.includes(String(expectedSampled.parameters.k_up_L_mol_s)), false);

    // List and export while active also withhold hidden environment parameters and seed
    const listData = await (await fetch(`${srv.baseUrl}/api/campaigns`, { headers: authHeaders })).json();
    assert.equal(listData.campaigns[0].scenario_id, null);
    assert.equal(JSON.stringify(listData).includes(String(fixedSeed)), false);

    const exportData = await (
      await fetch(`${srv.baseUrl}/api/campaigns/${cid}/export`, { headers: authHeaders })
    ).json();
    assert.equal(exportData.campaign.scenario_id, null);
    assert.equal(exportData.revealed_environment, null);
    assert.equal(JSON.stringify(exportData).includes(String(fixedSeed)), false);

    // Exceeding Gemini hourly/per-minute limit (4 calls limit, 3 already consumed) returns 429
    const quotaHit = await fetch(`${srv.baseUrl}/api/campaigns`, {
      method: "POST",
      headers: authHeaders,
      body: JSON.stringify({
        scientific_question: "Second campaign exceeding Gemini quota",
        provider_type: "simulator",
        cost_budget: 10,
        time_budget: 12,
        max_cycles: 3,
      }),
    });
    assert.equal(quotaHit.status, 429);

    // Abort active campaign, then hidden physical parameters may be revealed via ?reveal=true (no forced categorical label)
    const abortRes = await fetch(`${srv.baseUrl}/api/campaigns/${cid}/resume`, {
      method: "POST",
      headers: authHeaders,
      body: JSON.stringify({ action: "abort", note: "done" }),
    });
    assert.equal(abortRes.status, 200);

    const hiddenAfterStop = await (
      await fetch(`${srv.baseUrl}/api/campaigns/${cid}?reveal=false`, { headers: authHeaders })
    ).json();
    assert.equal(hiddenAfterStop.revealed_environment, null);
    assert.equal(hiddenAfterStop.revealed_scenario, null);

    const revealedAfterStop = await (
      await fetch(`${srv.baseUrl}/api/campaigns/${cid}?reveal=true`, { headers: authHeaders })
    ).json();
    assert.equal(revealedAfterStop.campaign.scenario_id, null);
    assert.equal(revealedAfterStop.revealed_scenario, null);
    assert.equal(revealedAfterStop.revealed_environment.seed, fixedSeed);
    assert.deepEqual(revealedAfterStop.revealed_environment.parameters, expectedSampled.parameters);
    assert.ok(revealedAfterStop.revealed_environment.assumed_ranges.k_up_L_mol_s);
  } finally {
    await srv.close();
  }
});

test("GeminiUsageLimiter enforces per-minute, per-hour, and per-campaign bounds", () => {
  const lim = new GeminiUsageLimiter({
    maxCallsPerMinute: 10,
    maxCallsPerHour: 10,
    maxCallsPerCampaign: 2,
  });
  lim.checkAndConsume("cmp_a");
  lim.checkAndConsume("cmp_a");
  assert.throws(() => lim.checkAndConsume("cmp_a"), GeminiQuotaError);
  lim.checkAndConsume("cmp_b");
});

test("validateJsonSchema rejects malformed Gemini responses before evidence integration", async () => {
  assert.throws(
    () =>
      validateJsonSchema(
        { hypotheses: "not-an-array", open_questions: [] },
        LLMHypothesisGenerationJsonSchema
      ),
    SchemaValidationError
  );

  assert.throws(
    () =>
      validateJsonSchema(
        {
          predictions: [
            {
              hypothesis_id: "H1",
              protocol_id: "P2_prep_fe_purified_o2",
              expected_outcome: "invalid_enum_value",
              reasoning: "bad",
            },
          ],
          ambiguity_notes: [],
        },
        LLMPredictionMatrixJsonSchema
      ),
    SchemaValidationError
  );

  // Orchestrator rejects invalid prediction schema before saving any frozen predictions or evidence
  const badLlm: LLMClient = {
    model_id: "bad-llm",
    async generateStructured<T>(params: { role: string }): Promise<[T, LLMCallMeta]> {
      const meta: LLMCallMeta = {
        model_id: "bad-llm",
        prompt_hash: "h",
        input_tokens: 1,
        output_tokens: 1,
        latency_ms: 1,
      };
      if (params.role === "hypothesis_generation") {
        return [
          {
            hypotheses: [
              {
                hypothesis_id: "H1",
                statement: "S",
                kind: "physical_mechanism",
                assumptions: [],
                falsifiers: [],
                coexists_with: [],
                rationale: "R",
              },
            ],
            open_questions: [],
          } as T,
          meta,
        ];
      }
      if (params.role === "adversarial_critic") {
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
      // Malformed prediction_matrix output (invalid expected_outcome enum)
      return [
        {
          predictions: [
            {
              hypothesis_id: "H1",
              protocol_id: "P2_prep_fe_purified_o2",
              expected_outcome: "fabricated_outcome",
              reasoning: "bad",
            },
          ],
          ambiguity_notes: [],
        } as T,
        meta,
      ];
    },
  };

  const db = new ScientificMemoryDB();
  const testbed = getNiFeTestbedSpec();
  const cfg = createCampaignConfig({
    scientific_question: "Q",
    testbed_id: testbed.testbed_id,
    provider_type: "simulator",
    scenario_id: "S1_dominant_prep",
    model_id: "bad-llm",
    total_cost_budget: 10,
    total_time_budget_hr: 10,
    remaining_cost_budget: 10,
    remaining_time_budget_hr: 10,
  });
  db.createCampaign(cfg);
  const orch = new DiscoveryOrchestrator({
    db,
    llm: badLlm,
    testbed,
    provider: new NiFeSimulatorProvider("S1_dominant_prep", 1),
    campaignId: cfg.campaign_id,
  });
  await assert.rejects(() => orch.invokeStart(), SchemaValidationError);
  assert.equal(db.listFrozenPredictions(cfg.campaign_id).length, 0);
  assert.equal(db.listEvidence(cfg.campaign_id).length, 0);
});

test("numerical solver fails explicitly when integration does not reach requested time horizon", () => {
  const baseParams = HIDDEN_SCENARIOS.S1_dominant_prep;

  // Exhausting step budget before reaching duration_s must fail explicitly
  assert.throws(
    () =>
      integrateCoupledStage({
        params: baseParams,
        n_surf_0: 1e-9,
        n_elec_0: 1e-7,
        n_bulk_0: 1e-7,
        ecsa_0: 1.0,
        duration_s: 3600,
        maxSteps: 3,
      }),
    (err: unknown) =>
      err instanceof NumericalIntegrationError &&
      err.message.includes("failed to reach requested time horizon")
  );

  // Non-finite inputs must fail explicitly
  assert.throws(
    () =>
      integrateCoupledStage({
        params: baseParams,
        n_surf_0: 0,
        n_elec_0: 0,
        n_bulk_0: 0,
        ecsa_0: 1.0,
        duration_s: Number.NaN,
      }),
    NumericalIntegrationError
  );

  // Extreme stiffness collapsing step size must fail explicitly instead of silently truncating
  assert.throws(
    () =>
      integrateCoupledStage({
        params: { ...baseParams, k_up_L_mol_s: 1e35, k_dis_s: 1e35 },
        n_surf_0: 1e-9,
        n_elec_0: 1e-5,
        n_bulk_0: 1e-7,
        ecsa_0: 1.0,
        duration_s: 3600,
        maxSteps: 20,
      }),
    NumericalIntegrationError
  );
});

test("automatic environment initialization is reproducible, physically consistent, frozen across runs, and free of causal/parameter leaks", () => {
  // 1) Reproducibility: identical seeds yield identical sampled parameters & observation sequences
  const envA = samplePhysicalEnvironment(314159);
  const envB = samplePhysicalEnvironment(314159);
  const envC = samplePhysicalEnvironment(271828);

  assert.deepEqual(envA.parameters, envB.parameters);
  assert.notDeepEqual(envA.parameters, envC.parameters);

  const testbed = getNiFeTestbedSpec();
  const protocols = testbed.baseline_protocols;
  const simA = NiFeSimulatorProvider.fromSampledEnvironment(envA);
  const simB = NiFeSimulatorProvider.fromSampledEnvironment(envB);

  const seqPids = [
    "P0_clean_blank_check",
    "P2_prep_fe_purified_o2",
    "P3_cond_fe_uptake_o2",
    "P6_group_a_working_cell_audit",
    "P10_ecsa_ratio_after_cond_fe",
  ];
  const protoMap = new Map(protocols.map((p) => [p.protocol_id, p]));

  seqPids.forEach((pid, idx) => {
    const req = buildBlindExperimentRequest({
      campaignId: "cmp_repro",
      cycleNumber: idx + 1,
      protocol: protoMap.get(pid)!,
      runOrder: idx + 1,
      rankingJustification: "repro check",
    });
    const evA = simA.execute(toBlindCommand(req));
    const evB = simB.execute(toBlindCommand(req));
    assert.equal(evA.observable_value, evB.observable_value);
    assert.equal(evA.control_passed, evB.control_passed);

    // Evidence records must not disclose seed or frozen parameters
    const serialized = JSON.stringify(evA);
    assert.equal(serialized.includes(String(envA.seed)), false);
    assert.equal(serialized.includes(String(envA.parameters.k_up_L_mol_s)), false);
  });

  // 2) Frozen parameters while physical state evolves naturally across runs
  assert.deepEqual(simA.getFrozenParameters(), envA.parameters);
  const stateBefore = simA.exportState();
  const runMore = buildBlindExperimentRequest({
    campaignId: "cmp_repro",
    cycleNumber: 6,
    protocol: protoMap.get("P4_group_b_transfer_clean_o2")!,
    runOrder: 6,
    rankingJustification: "evolve check",
  });
  simA.execute(toBlindCommand(runMore));
  assert.deepEqual(simA.getFrozenParameters(), envA.parameters);
  const stateAfter = simA.exportState();
  assert.equal(Number(stateAfter.run_counter), Number(stateBefore.run_counter) + 1);
  assert.notEqual(
    Number(stateAfter.total_fe_introduced_mol),
    Number(stateBefore.total_fe_introduced_mol)
  );

  // 3) Environment consistency & ODE conservation across 40 independent seeds and all experimental protocols
  for (let i = 1; i <= 40; i += 1) {
    const seed = i * 7919 + 13;
    const sampled = samplePhysicalEnvironment(seed);
    for (const [key, spec] of Object.entries(PHYSICAL_PARAMETER_RANGES)) {
      const val = sampled.parameters[key as keyof typeof PHYSICAL_PARAMETER_RANGES];
      assert.ok(Number.isFinite(val), `${key} must be finite`);
      assert.ok(val >= spec.min && val <= spec.max, `${key}=${val} out of [${spec.min}, ${spec.max}]`);
    }
    assert.ok(sampled.parameters.ecsa_max >= 1.0);
    if (sampled.parameters.k_etch_L_mol_s <= 0) {
      assert.equal(sampled.parameters.ecsa_max, 1.0);
    }

    const sim = NiFeSimulatorProvider.fromSampledEnvironment(sampled);
    protocols.forEach((proto, idx) => {
      const req = buildBlindExperimentRequest({
        campaignId: `cmp_cons_${i}`,
        cycleNumber: idx + 1,
        protocol: proto,
        runOrder: idx + 1,
        rankingJustification: "consistency sweep",
      });
      const ev = sim.execute(toBlindCommand(req));
      const massErr = Number(ev.raw_metadata.ode_mass_balance_error_mol);
      assert.ok(massErr < 1e-12, `Mass balance violated for seed ${seed}, ${proto.protocol_id}: ${massErr}`);
      assert.ok(ev.observable_value !== null && Number.isFinite(ev.observable_value));
    });
  }

  // 4) Domain summary exposes capabilities/observables/limitations without predefined causal list
  const summary = testbed.domain_summary.toLowerCase();
  assert.equal(summary.includes("preparation-incorporated fe, electrolyte fe uptake"), false);
  assert.equal(summary.includes("cell carryover contamination, and fe-assisted"), false);
  assert.ok(summary.includes("ecsa") || summary.includes("oer"));
  assert.ok(summary.includes("detection limit") || summary.includes("0.05 um"));
});

test(
  "live campaign streams validated steps before approval, then measurements and revisions without simulator secrets",
  { timeout: 8000 },
  async () => {
    let release!: () => void;
    const gate = new Promise<void>((resolve) => {
      release = resolve;
    });
    const srv = await startTestServer({
      usageLimiter:new GeminiUsageLimiter({maxCallsPerMinute:30,maxCallsPerHour:100,maxCallsPerCampaign:30}),
      getEnvPasscode: () => "test-operator",
      generateEnvironmentSeed: () => 987654321,
      createLlmClient(options) {
        const inner = new ValidHttpTestLLM(options);
        return {
          model_id: inner.model_id,
          async generateStructured<T>(
            input: Parameters<LLMClient["generateStructured"]>[0],
          ): Promise<[T, LLMCallMeta]> {
            if (input.role === "hypothesis_generation") await gate;
            if (input.role === "sequential_refinement") {
              return [
                {
                  revisions: [],
                  new_hypotheses: [],
                  interpretation_summary: "More evidence needed.",
                  unresolved_uncertainties: [],
                  recommend_abstention: false,
                  abstention_reason: "",
                } as T,
                {
                  model_id: inner.model_id,
                  latency_ms: 1,
                  input_tokens: 10,
                  output_tokens: 10,
                  prompt_hash: "test",
                },
              ];
            }
            return inner.generateStructured<T>(input);
          },
        };
      },
    });
    try {
      const { token } = await (
        await fetch(srv.baseUrl + "/api/auth/login", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ passcode: "test-operator" }),
        })
      ).json();
      const post = (path: string, payload: object) =>
        fetch(srv.baseUrl + "/api/campaigns" + path, {
          method: "POST",
          headers: {
            Authorization: "Bearer " + token,
            "Content-Type": "application/json",
            Accept: "application/x-ndjson",
          },
          body: JSON.stringify(payload),
        });
      const { readCampaign } = await import("../src/Dashboard.tsx");
      const steps: string[] = [];
      const cid = await readCampaign(
        await post("", { scientific_question: "What explains activity?", max_cycles: 2 }),
        (frame) => {
          const step = frame.runtime_events.at(-1);
          if (step) steps.push(step.node_name);
          if (step?.node_name === "hypothesis_generation") release();
          if (step?.node_name === "adversarial_critic") assert.equal(frame.hypotheses.length, 2);
          assert.equal(frame.evidence.length, 0);
          assert.doesNotMatch(
            JSON.stringify(frame),
            /987654321|k_up_L_mol_s|ground_truth_label|systemPrompt|raw_metadata/,
          );
        },
      );
      assert.ok(steps.includes("hypothesis_generation") && steps.includes("ranking"));
      const after: string[] = [];
      const resumed = await readCampaign(
        await post("/" + cid + "/resume", { payload: { action: "approve" } }),
        (frame) => {
          const step = frame.runtime_events.at(-1);
          if (step) after.push(step.node_name);
          if (step?.node_name === "sequential_refinement") {
            assert.equal(frame.evidence.length, 1);
            assert.ok(frame.integration_results.length > 0);
          }
          assert.doesNotMatch(
            JSON.stringify(frame),
            /987654321|k_up_L_mol_s|ground_truth_label|systemPrompt|raw_metadata/,
          );
        },
      );
      assert.equal(resumed, cid);
      assert.ok(
        after.includes("execution") &&
          after.includes("comparison") &&
          after.includes("sequential_refinement"),
      );
    } finally {
      release();
      await srv.close();
    }
  },
);

test("dashboard handles split frames, rejected requests and interrupted connections without retries", async () => {
  const { readCampaign } = await import("../src/Dashboard.tsx");
  const stream = (body: string) =>
    new Response(
      new ReadableStream({
        start(controller) {
          for (const byte of new TextEncoder().encode(body)) controller.enqueue(Uint8Array.of(byte));
          controller.close();
        },
      }),
      { headers: { "Content-Type": "application/x-ndjson" } },
    );
  const first = JSON.stringify({ progress: { campaign: { scientific_question: "O₂?" } } }) + "\n";
  let received = "";
  await assert.rejects(
    readCampaign(stream(first + '{"status":429,"data":{"error":"Quota reached"}}\n'), (frame) => {
      received = frame.campaign.scientific_question;
    }),
    /Quota reached/,
  );
  assert.equal(received, "O₂?");
  await assert.rejects(
    readCampaign(stream(first), () => {}),
    /interrupted/,
  );
  await assert.rejects(
    readCampaign(Response.json({ error: "Sign in" }, { status: 401 }), () => {}),
    /Sign in/,
  );
});

test("dashboard explains HTML gateway errors without blindly retrying", async () => {
  const { readCampaign } = await import("../src/Dashboard.tsx");
  for (const status of [504, 200]) {
    await assert.rejects(
      readCampaign(new Response("<html><h1>Gateway error</h1></html>", {
        status, headers: { "Content-Type": "text/html" },
      }), () => assert.fail("HTML must not be considered scientific progress")),
      new RegExp("HTML page \\(HTTP " + status + "\\) instead of JSON")
    );
  }
});

test("quota scheduler enforces spacing, one in flight, input-token window and persistent daily quotas", async () => {
  const {GeminiPauseError, nextPacificDay}=await import("../src/server/security.ts");
  const fs=await import("node:fs");
  const os=await import("node:os");
  const path=await import("node:path");
  const dir=fs.mkdtempSync(path.join(os.tmpdir(),"discovery-quota-"));
  const file=path.join(dir,"usage.json");
  let now=Date.parse("2026-12-24T12:00:00Z");
  const opts={now:()=>now,stateFile:file,maxCallsPerCampaign:16};
  try {
    let lim=new GeminiUsageLimiter(opts);
    const first=lim.reserve("gemini-helium","c1",30000);
    assert.throws(()=>lim.reserve("gemini-3.5-flash-lite","c2",10),GeminiPauseError);
    first.complete(30000);
    assert.throws(()=>lim.reserve("gemini-helium","c1",10),GeminiPauseError);
    now+=20001;
    assert.throws(()=>lim.reserve("gemini-helium","c1",30000),GeminiPauseError);
    lim.reserve("gemini-helium","c1",100).complete(100);
    // With elapsed minutes, daily accounting (not per-minute rejection) gates calls.
    for(let i=2;i<15;i++){now+=61000;lim.reserve("gemini-helium","c"+i,100).complete(100);}
    lim=new GeminiUsageLimiter(opts); // same quota ledger after a process restart
    now+=61000;
    assert.throws(()=>lim.reserve("gemini-helium","another",50),(e:any)=>e instanceof GeminiPauseError&&!e.autoRetry&&e.retryAt>=nextPacificDay(now));
    lim.reserve("gemini-3.5-flash-lite","lite",50).complete(50);
    now=nextPacificDay(now)+20001;
    lim.reserve("gemini-helium","new-day",50).complete(50);
  } finally { fs.rmSync(dir,{recursive:true,force:true}); }
});

test("503 is retried at bounded delays; daily quota pauses until provider reset; no retry for ordinary 400",async()=>{
  const {classifyGeminiError}=await import("../src/server/llm.ts");
  const now=Date.parse("2026-12-24T12:00:00Z");
  const err=new Error("503 gemini-3.5-flash-lite is experiencing high demand");
  assert.equal(classifyGeminiError(err,1,now,0)?.retryAt,now+30000);
  assert.equal(classifyGeminiError(err,2,now,0)?.retryAt,now+60000);
  assert.equal(classifyGeminiError(err,3,now,0)?.autoRetry,false);
  const daily=classifyGeminiError(new Error("429 per day quota exceeded. Retry in 21h45m41s"),1,now,0)!;
  assert.equal(daily.autoRetry,false);
  assert.ok(daily.retryAt>=now+(21*3600+45*60+41)*1000);
  assert.equal(classifyGeminiError(new Error("400 bad request"),1,now,0),null);
});

test("quota classification uses violated quota IDs, not generic daily help or long retry hints",async()=>{
  const {classifyGeminiError}=await import("../src/server/llm.ts");
  const {nextPacificDay}=await import("../src/server/security.ts");
  const now=Date.parse("2026-12-24T12:00:00Z");
  const message="Resource exhausted. Check your per minute and daily quota limits.";
  const response=(quotaId:string,retryDelay:string,model="gemini-3.5-flash-lite")=>({
    status:429,error:{message,code:429,details:[
      {"@type":"type.googleapis.com/google.rpc.QuotaFailure",violations:[{quotaId,quotaMetric:"generativelanguage.googleapis.com/generate_content_free_tier_requests",quotaDimensions:{model}}]},
      {"@type":"type.googleapis.com/google.rpc.RetryInfo",retryDelay}
    ]}
  });
  const minute=classifyGeminiError(response("GenerateRequestsPerMinutePerProjectPerModel-FreeTier","15s"),1,now,0)!;
  assert.equal(minute.retryAt,now+60000);
  assert.equal(minute.autoRetry,true);
  assert.match(minute.message,/daily exhaustion not confirmed/);
  const ambiguous=classifyGeminiError(new Error("429 "+message),1,now,0)!;
  assert.equal(ambiguous.retryAt,now+60000);
  assert.equal(ambiguous.autoRetry,true);
  const daily=classifyGeminiError(response("GenerateRequestsPerDayPerProjectPerModel-FreeTier","15s"),1,now,0,"gemini-3.5-flash-lite")!;
  assert.equal(daily.retryAt,nextPacificDay(now));
  assert.equal(daily.autoRetry,false);
  assert.match(daily.message,/Reported quota model: gemini-3.5-flash-lite/);
  const extended=classifyGeminiError(response("GenerateRequestsPerMinutePerProjectPerModel-FreeTier","7200s"),1,now,0)!;
  assert.equal(extended.retryAt,now+7200000);
  assert.equal(extended.autoRetry,false);
  assert.match(extended.message,/daily exhaustion not confirmed/);
  const plain=classifyGeminiError(new Error("429 Rate limit exceeded for model gemini-3.8-flash (limit: 20 requests per day on Free Tier). Please retry in 2h10m3s"),1,now,0)!;
  assert.equal(plain.autoRetry,false);
  assert.ok(plain.retryAt>=nextPacificDay(now));
  assert.equal(classifyGeminiError(response("GenerateRequestsPerMinutePerProjectPerModel-FreeTier","5s"),3,now,0)?.autoRetry,false);
});

test("legacy ambiguous Lite block becomes a manual recheck without resetting usage",async()=>{
  const {GeminiPauseError}=await import("../src/server/security.ts");
  const fs=await import("node:fs");
  const os=await import("node:os");
  const path=await import("node:path");
  const dir=fs.mkdtempSync(path.join(os.tmpdir(),"discovery-legacy-quota-"));
  const file=path.join(dir,"usage.json");
  let now=Date.parse("2026-12-24T12:00:00Z");
  const model="gemini-3.5-flash-lite";
  const old="Gemini daily quota exhausted. Campaign saved; resume after provider reset.";
  try {
    const opts={stateFile:file,now:()=>now,maxCallsPerCampaign:2};
    let lim=new GeminiUsageLimiter(opts);
    lim.reserve(model,"existing",100).complete(100);
    lim.blockModel(model,new GeminiPauseError(old,now+17*3600000,false));
    lim.blockModel("gemini-3.8-flash",new GeminiPauseError(old,now+17*3600000,false));
    lim=new GeminiUsageLimiter(opts);
    assert.throws(()=>lim.reserve(model,"existing",100),(e:any)=>e instanceof GeminiPauseError&&e.retryAt===now+120000&&!e.autoRetry);
    now+=120001;
    lim=new GeminiUsageLimiter(opts);
    lim.reserve(model,"existing",100).complete(100);
    now+=20001;
    assert.throws(()=>lim.reserve(model,"existing",100),/campaign Gemini attempt budget/);
    assert.throws(()=>lim.reserve("gemini-3.8-flash","fresh",100),(e:any)=>e instanceof GeminiPauseError&&e.retryAt>now+3600000);
    lim.blockModel(model,new GeminiPauseError("Gemini reported a daily quota violation ("+model+").",now+17*3600000,false));
    lim=new GeminiUsageLimiter(opts);
    assert.throws(()=>lim.reserve(model,"fresh",100),(e:any)=>e instanceof GeminiPauseError&&e.retryAt>now+3600000);
  } finally { fs.rmSync(dir,{recursive:true,force:true}); }
});

test("actual SDK quota error preserves the violated minute quota even when daily is in help text",async()=>{
  const {GeminiClient}=await import("../src/server/llm.ts");
  const {GeminiPauseError}=await import("../src/server/security.ts");
  let requests=0;
  const srv=http.createServer((_req,res)=>{
    requests++;
    res.writeHead(429,{"Content-Type":"application/json"});
    res.end(JSON.stringify({error:{code:429,message:"Check daily and minute quotas.",status:"RESOURCE_EXHAUSTED",details:[
      {"@type":"type.googleapis.com/google.rpc.QuotaFailure",violations:[{quotaId:"GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}]},
      {"@type":"type.googleapis.com/google.rpc.RetryInfo",retryDelay:"70s"}
    ]}}));
  });
  await new Promise<void>(resolve=>srv.listen(0,"127.0.0.1",resolve));
  try {
    const db=new ScientificMemoryDB();
    const llm=new GeminiClient({db,apiKey:"fixture-only-not-a-real-key",modelId:"gemini-3.5-flash-lite",baseUrl:`http://127.0.0.1:${(srv.address() as AddressInfo).port}`});
    const request={role:"hypothesis_generation",systemPrompt:"Return valid JSON",userPrompt:"fixture",schema:{type:"object"},campaignId:"fixture",cycleNumber:1};
    const start=Date.now();
    await assert.rejects(()=>llm.generateStructured(request),(e:any)=>e instanceof GeminiPauseError&&e.autoRetry&&e.retryAt>=start+70000&&e.retryAt<start+90000&&/daily exhaustion not confirmed/.test(e.message));
    await assert.rejects(()=>llm.generateStructured(request),GeminiPauseError);
    assert.equal(requests,1);
    assert.equal(db.listLlmCalls("fixture").length,1);
  } finally { await new Promise<void>(resolve=>srv.close(()=>resolve())); }
});

test("actual Gemini SDK on an injected local 503 transport sends exactly one HTTP request",async()=>{
  const {GeminiClient}=await import("../src/server/llm.ts");
  const {GeminiPauseError}=await import("../src/server/security.ts");
  let requests=0;
  const srv=http.createServer((_req,res)=>{
    requests++;
    res.writeHead(503,{"Content-Type":"application/json"});
    res.end(JSON.stringify({error:{code:503,message:"temporarily unavailable",status:"UNAVAILABLE"}}));
  });
  await new Promise<void>(resolve=>srv.listen(0,"127.0.0.1",resolve));
  try {
    const db=new ScientificMemoryDB();
    const llm=new GeminiClient({db,apiKey:"fixture-only-not-a-real-key",modelId:"gemini-3.5-flash-lite",baseUrl:`http://127.0.0.1:${(srv.address() as AddressInfo).port}`});
    const request={role:"prediction_matrix",systemPrompt:"Return valid JSON",userPrompt:"fixture",schema:{type:"object"},campaignId:"fixture",cycleNumber:1};
    await assert.rejects(()=>llm.generateStructured(request),GeminiPauseError);
    await assert.rejects(()=>llm.generateStructured(request),GeminiPauseError);
    assert.equal(requests,1);
    assert.equal(db.listLlmCalls("fixture").length,1);
  } finally { await new Promise<void>(resolve=>srv.close(()=>resolve())); }
});

test("paused prediction checkpoints resume without replaying completed reasoning or evidence; no L0 experiment",async()=>{
  const {GeminiPauseError}=await import("../src/server/security.ts");
  const calls: string[]=[];
  let interruptedStart=false,interruptedResume=false;
  const srv=await startTestServer({
    getEnvPasscode:()=>"test-operator",
    generateEnvironmentSeed:()=>987654321,
    usageLimiter:new GeminiUsageLimiter({maxCallsPerMinute:30,maxCallsPerHour:100,maxCallsPerCampaign:30}),
    createLlmClient(options) {
      const inner=new ValidHttpTestLLM(options);
      return {
        model_id:inner.model_id,
        async generateStructured<T>(input:Parameters<LLMClient["generateStructured"]>[0]):Promise<[T,LLMCallMeta]> {
          calls.push(input.role+":"+input.cycleNumber);
          if(input.role==="prediction_matrix"){
            if(input.cycleNumber===1&&!interruptedStart){interruptedStart=true;throw new GeminiPauseError("mock busy",Date.now()+40,true);}
            if(input.cycleNumber===2&&!interruptedResume){interruptedResume=true;throw new GeminiPauseError("mock busy again",Date.now()+40,true);}
          }
          if(input.role==="sequential_refinement") return [{revisions:[],new_hypotheses:[],interpretation_summary:"Evidence reviewed",unresolved_uncertainties:[],recommend_abstention:false,abstention_reason:""} as T,{model_id:inner.model_id,prompt_hash:"fixture",latency_ms:0,input_tokens:10,output_tokens:10}];
          return inner.generateStructured<T>(input);
        }
      };
    }
  });
  try {
    const {token}=await(await fetch(srv.baseUrl+"/api/auth/login",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({passcode:"test-operator"})})).json();
    const headers={Authorization:"Bearer "+token,"Content-Type":"application/json"};
    const post=async (url:string,body:object)=>{
      const response=await fetch(srv.baseUrl+"/api/campaigns"+url,{method:"POST",headers,body:JSON.stringify(body)});
      assert.equal(response.status,200);return response.json();
    };
    const {campaign_id:cid}=await post("",{scientific_question:"Explain activity",max_cycles:3});
    const get=async()=>await(await fetch(srv.baseUrl+"/api/campaigns/"+cid+"?reveal=true",{headers})).json();
    let shot=await get();
    assert.equal(shot.campaign.status,"active");assert.equal(shot.pause.stage,"predict");assert.equal(shot.revealed_environment,null);assert.equal(shot.evidence.length,0);
    await new Promise(r=>setTimeout(r,65));
    await post("/"+cid+"/resume",{payload:{action:"continue"}});
    shot=await get();assert.ok(shot.pending_interrupt);assert.equal(shot.pause,null);
    assert.notEqual(shot.pending_interrupt.request.protocol_id,"P00_thermo_potential_sanity");
    assert.ok(shot.shortlisted_protocol_ids.length<=5);assert.ok(shot.focused_hypothesis_ids.length<=6);
    assert.equal(calls.filter(x=>x==="hypothesis_generation:1").length,1);
    assert.equal(calls.filter(x=>x==="adversarial_critic:1").length,1);
    await post("/"+cid+"/resume",{payload:{action:"approve"}});
    shot=await get();assert.equal(shot.evidence.length,1);assert.equal(shot.pause.stage,"predict");assert.equal(shot.revealed_environment,null);
    const cost=shot.campaign.remaining_cost_budget,ev=shot.evidence[0].evidence_id, before=calls.filter(x=>x==="sequential_refinement:2").length;
    await new Promise(r=>setTimeout(r,65));
    await post("/"+cid+"/resume",{payload:{action:"continue"}});
    shot=await get();assert.equal(shot.evidence.length,1);assert.equal(shot.evidence[0].evidence_id,ev);assert.equal(shot.campaign.remaining_cost_budget,cost);
    assert.equal(calls.filter(x=>x==="sequential_refinement:2").length,before);
    assert.equal(calls.filter(x=>x==="prediction_matrix:1").length,2);assert.equal(calls.filter(x=>x==="prediction_matrix:2").length,2);
  } finally {await srv.close();}
});

test("inconclusive control evidence skips revision and critique; duplicates and minor wording changes never multiply active hypotheses",async()=>{
  const {ManualUploadProvider}=await import("../src/server/providers/replay_manual.ts");
  const testbed=getNiFeTestbedSpec(),db=new ScientificMemoryDB();
  const provider=new ManualUploadProvider();
  const cfg=createCampaignConfig({scientific_question:"Fixture scientific question",testbed_id:testbed.testbed_id,provider_type:"manual_upload",scenario_id:null,model_id:"fixture",total_cost_budget:12,total_time_budget_hr:16,remaining_cost_budget:12,remaining_time_budget_hr:16,max_cycles:3});
  db.createCampaign(cfg);
  const calls:string[]=[];
  const draft=(i:number,statement="Distinct fixture claim "+i)=>({hypothesis_id:"H"+i,statement,kind:i===2?"artefact":"physical_mechanism",assumptions:["testable"],falsifiers:["opposite observed"],coexists_with:[],rationale:"fixture"});
  const meta={model_id:"fixture",prompt_hash:"fixture",input_tokens:1,output_tokens:1,latency_ms:0};
  const llm:LLMClient={model_id:"fixture",async generateStructured<T>(input:Parameters<LLMClient["generateStructured"]>[0]):Promise<[T,LLMCallMeta]> {
    calls.push(input.role+":"+input.cycleNumber);
    let value:unknown;
    if(input.role==="hypothesis_generation")value={hypotheses:[...Array.from({length:6},(_,i)=>draft(i+1)),draft(99,"Distinct fixture claim 1")],open_questions:[]};
    else if(input.role==="adversarial_critic")value={additional_hypotheses:[draft(98,"Distinct fixture claim 2"),draft(7)],potential_confounders:[],missing_controls:[],measurement_limitations:[],suggested_protocol_gap:""};
    else if(input.role==="prediction_matrix"){
      const ids=[...input.userPrompt.matchAll(/^- (H\d+) \(v/mg)].map(m=>m[1]);
      const pids=[...input.userPrompt.matchAll(/^- (P\w+):/mg)].map(m=>m[1]);
      assert.ok(ids.length<=6&&pids.length<=5);
      value={predictions:ids.flatMap((id,i)=>pids.map(pid=>({hypothesis_id:id,protocol_id:pid,expected_outcome:input.cycleNumber===1?"unobservable":i===0?"higher":"unchanged",reasoning:"fixture"}))),ambiguity_notes:[]};
    }else if(input.role==="sequential_refinement"){
      const old=db.getLatestHypotheses(cfg.campaign_id);
      value={revisions:old.map(h=>({hypothesis_id:h.hypothesis_id,new_status:h.status,updated_statement:h.statement,updated_assumptions:h.assumptions,updated_falsifiers:["Minor change to wording"],revision_rationale:"fixture"})),new_hypotheses:[draft(97,"Distinct fixture claim 1"),draft(8)],interpretation_summary:"Reviewed",unresolved_uncertainties:[],recommend_abstention:false,abstention_reason:""};
    }else throw new Error(input.role);
    return [value as T,meta];
  }};
  const orch=new DiscoveryOrchestrator({db,llm,testbed,provider,campaignId:cfg.campaign_id});
  let state=await orch.invokeStart();
  assert.equal(db.getLatestHypotheses(cfg.campaign_id).length,7);
  assert.equal(state.focused_hypothesis_ids.length,6);
  const observe=async ()=>{
    state=await orch.invokeResume({action:"approve"});
    assert.equal(state.pending_interrupt?.type,"manual_evidence_required");
    const req=state.pending_interrupt!.request;
    provider.submitForRequest(String(req.request_id),{protocol_id:req.protocol_id,observable_name:req.observable_name,observable_unit:req.observable_unit,observable_value:5.2,baseline_value:5.2,uncertainty:0.01,control_passed:true,operating_conditions:req.intervention_params});
    state=await orch.invokeResume({uploaded:true});
  };
  await observe();
  assert.ok(!calls.includes("sequential_refinement:2")&&!calls.includes("adversarial_critic:2"));
  assert.equal(db.getLatestHypotheses(cfg.campaign_id).length,7);
  assert.ok(state.pending_interrupt);
  await observe();
  assert.ok(calls.includes("sequential_refinement:3"));
  const latest=db.getLatestHypotheses(cfg.campaign_id);
  assert.ok(latest.every(h=>!h.hypothesis_id.includes("_refined_")));
  assert.equal(latest.filter(h=>h.statement==="Distinct fixture claim 1").length,1);
  assert.equal(latest.length,8);
  assert.equal(db.listEvidence(cfg.campaign_id).length,2);
});

test("SDK completed response reports thinking tokens and sends bounded thinking/output config",async()=>{
  const {GeminiClient}=await import("../src/server/llm.ts");
  let observed:Record<string,any>={};
  const srv=http.createServer(async(req,res)=>{
    const chunks:Buffer[]=[];for await(const c of req)chunks.push(Buffer.from(c));
    observed=JSON.parse(Buffer.concat(chunks).toString("utf8"));
    res.writeHead(200,{"Content-Type":"application/json"});
    res.end(JSON.stringify({id:"fixture",status:"completed",steps:[{type:"model_output",content:[{type:"text",text:'{"valid":true}'}]}],usage:{total_input_tokens:100,total_output_tokens:5,total_thought_tokens:20,total_tokens:125}}));
  });
  await new Promise<void>(resolve=>srv.listen(0,"127.0.0.1",resolve));
  try{
    const db=new ScientificMemoryDB();
    const llm=new GeminiClient({db,apiKey:"fixture-only-not-a-real-key",modelId:"gemini-3.5-flash-lite",baseUrl:`http://127.0.0.1:${(srv.address() as AddressInfo).port}`});
    const [result,meta]=await llm.generateStructured<{valid:boolean}>({role:"prediction_matrix",systemPrompt:"Return valid JSON",userPrompt:"fixture",schema:{type:"object",properties:{valid:{type:"boolean"}},required:["valid"]},campaignId:"fixture"});
    assert.equal(result.valid,true);
    assert.equal(observed.generation_config.thinking_level,"low");
    assert.equal(observed.generation_config.max_output_tokens,4096);
    assert.equal(meta.thought_tokens,20);
    assert.equal(db.listLlmCalls("fixture")[0].total_tokens,125);
  }finally{await new Promise<void>(resolve=>srv.close(()=>resolve()));}
});
