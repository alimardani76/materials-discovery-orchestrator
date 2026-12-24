import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import express, { type NextFunction, type Request, type Response } from "express";
import { runBenchmarkSuite } from "./src/server/benchmarks.ts";
import { ScientificMemoryDB, SimulatorStateStore } from "./src/server/db.ts";
import {
  buildExperimentPlan,
  deriveScientificQuestionState,
  evaluateAdmissibleClaimUpdate,
} from "./src/server/engine.ts";
import { DiscoveryOrchestrator } from "./src/server/graph.ts";
import { GeminiClient, type LLMClient, MissingCredentialsError } from "./src/server/llm.ts";
import type { EvidenceProvider } from "./src/server/providers/base.ts";
import { getNiFeTestbedSpec } from "./src/server/providers/ni_fe_spec.ts";
import {
  HistoricalReplayProvider,
  ManualUploadProvider,
  parseEvidenceCsvOrJson,
} from "./src/server/providers/replay_manual.ts";
import {
  HIDDEN_SCENARIOS,
  NiFeSimulatorProvider,
  SCENARIO_GROUND_TRUTH,
  samplePhysicalEnvironment,
} from "./src/server/providers/simulator.ts";
import {
  type CampaignConfig,
  type ProviderType,
  SchemaValidationError,
  createCampaignConfig,
} from "./src/server/schemas.ts";
import {
  AuthManager,
  GeminiQuotaError,
  GeminiUsageLimiter,
  RequestValidationError,
} from "./src/server/security.ts";

// Minimal .env loader for local development without overwriting existing env vars
function loadDotenvIfPresent(): void {
  const envPath = path.resolve(process.cwd(), ".env");
  if (!fs.existsSync(envPath)) return;
  const lines = fs.readFileSync(envPath, "utf8").split(/\r?\n/);
  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line || line.startsWith("#") || !line.includes("=")) continue;
    const cleaned = line.startsWith("export ") ? line.slice(7).trim() : line;
    const eqIdx = cleaned.indexOf("=");
    if (eqIdx === -1) continue;
    const key = cleaned.slice(0, eqIdx).trim();
    let val = cleaned.slice(eqIdx + 1).trim();
    if (
      val.length >= 2 &&
      ((val.startsWith('"') && val.endsWith('"')) || (val.startsWith("'") && val.endsWith("'")))
    ) {
      val = val.slice(1, -1);
    }
    if (key && !(key in process.env)) {
      process.env[key] = val;
    }
  }
}

loadDotenvIfPresent();

export interface CreateAppOptions {
  db?: ScientificMemoryDB;
  simStateStore?: SimulatorStateStore;
  usageLimiter?: GeminiUsageLimiter;
  getEnvPasscode?: () => string;
  sessionSecret?: string;
  generateEnvironmentSeed?: () => number;
  createLlmClient?: (params: {
    db: ScientificMemoryDB;
    modelId: string;
    usageLimiter: GeminiUsageLimiter;
    campaignCallLimit?: number;
  }) => LLMClient;
}

const ALLOWED_PROVIDERS = new Set<ProviderType>(["simulator", "historical_replay", "manual_upload"]);
const ALLOWED_MODEL_RE = /^[a-zA-Z0-9._:-]{1,80}$/;

function assertFiniteInRange(value: unknown, name: string, min: number, max: number, integer = false): number {
  const num = Number(value);
  if (!Number.isFinite(num) || (integer && !Number.isInteger(num)) || num < min || num > max) {
    throw new RequestValidationError(`${name} must be a ${integer ? "whole number" : "number"} between ${min} and ${max}.`);
  }
  return num;
}

export function createApp(options?: CreateAppOptions) {
  const db = options?.db ?? new ScientificMemoryDB();
  const simStateStore = options?.simStateStore ?? new SimulatorStateStore();
  const usageLimiter = options?.usageLimiter ?? new GeminiUsageLimiter();
  const auth = new AuthManager({
    store: db,
    sessionSecret: options?.sessionSecret,
    getEnvPasscode: options?.getEnvPasscode,
  });

  const providers = new Map<string, EvidenceProvider>();
  const orchestrators = new Map<string, DiscoveryOrchestrator>();
  const activeCampaignLocks = new Set<string>();
  let benchmarkInProgress = false;

  const buildLlm = (modelId: string, campaignCallLimit?: number): LLMClient => {
    if (options?.createLlmClient) {
      return options.createLlmClient({ db, modelId, usageLimiter, campaignCallLimit });
    }
    return new GeminiClient({
      db,
      modelId,
      usageLimiter,
      campaignCallLimit,
    });
  };

  function getOrBuildProvider(
    cfg: CampaignConfig,
    replayRows?: Array<Record<string, unknown>>
  ): EvidenceProvider {
    const existing = providers.get(cfg.campaign_id);
    if (existing) return existing;

    let provider: EvidenceProvider;
    if (cfg.provider_type === "simulator") {
      const hiddenEnv = simStateStore.loadHiddenEnvironment(cfg.campaign_id);
      if (hiddenEnv) {
        provider = NiFeSimulatorProvider.fromSampledEnvironment(hiddenEnv, {
          stateStore: simStateStore,
          campaignId: cfg.campaign_id,
        });
      } else if (cfg.scenario_id) {
        provider = new NiFeSimulatorProvider(cfg.scenario_id, 42, {
          stateStore: simStateStore,
          campaignId: cfg.campaign_id,
        });
      } else {
        throw new Error(`Simulator campaign '${cfg.campaign_id}' is missing an initialized hidden environment.`);
      }
    } else if (cfg.provider_type === "historical_replay") {
      provider = new HistoricalReplayProvider(replayRows ?? [], "uploaded_historical_dataset");
    } else if (cfg.provider_type === "manual_upload") {
      provider = new ManualUploadProvider();
    } else {
      throw new Error(
        `Provider '${cfg.provider_type}' is an integration contract without a live endpoint configured.`
      );
    }
    providers.set(cfg.campaign_id, provider);
    return provider;
  }

  function getOrBuildOrchestrator(cfg: CampaignConfig, documents?: Array<[string,string]>, existingLlm?: LLMClient): DiscoveryOrchestrator {
    const key = `${cfg.campaign_id}::${cfg.model_id}`;
    const existing = orchestrators.get(key);
    if (existing) return existing;

    const campaignCallLimit = Math.min(16, cfg.max_cycles * 2 + 5);
    const llm = existingLlm ?? buildLlm(cfg.model_id, campaignCallLimit);
    const provider = getOrBuildProvider(cfg);
    const testbed = getNiFeTestbedSpec();
    const orch = new DiscoveryOrchestrator({
      db,
      llm,
      testbed,
      provider,
      campaignId: cfg.campaign_id,
      autoApprove: false,
      documents,
    });
    orchestrators.set(key, orch);
    return orch;
  }

  const app = express();
  app.use(express.json({ limit: "1mb" }));

  app.use("/api", (_req, res, next) => {
    res.setHeader("Cache-Control", "no-store");
    next();
  });

  // --- Authentication endpoints (public) -----------------------------------

  app.get("/api/auth/status", (req, res) => {
    const tokenPayload = auth.verifyBearerHeader(req.headers.authorization);
    res.json({
      authenticated: tokenPayload !== null,
      auth_mode: auth.getAuthMode(),
    });
  });

  app.post("/api/auth/setup", (req, res) => {
    try {
      const passcode = typeof req.body?.passcode === "string" ? req.body.passcode : "";
      const result = auth.claimInitialPasscode(passcode);
      res.json(result);
    } catch (err) {
      if (err instanceof RequestValidationError) {
        res.status(400).json({ error: err.message });
        return;
      }
      const msg = err instanceof Error ? err.message : String(err);
      if (msg.startsWith("CONFLICT:")) {
        res.status(409).json({ error: msg.replace(/^CONFLICT:\s*/, "") });
        return;
      }
      res.status(500).json({ error: msg });
    }
  });

  app.post("/api/auth/login", (req, res) => {
    try {
      const passcode = typeof req.body?.passcode === "string" ? req.body.passcode : "";
      const clientKey = req.ip || "default";
      const result = auth.login(passcode, clientKey);
      res.json(result);
    } catch (err) {
      if (err instanceof GeminiQuotaError) {
        res.status(429).json({ error: err.message });
        return;
      }
      const msg = err instanceof Error ? err.message : String(err);
      if (msg.startsWith("CONFLICT:")) {
        res.status(409).json({ error: msg.replace(/^CONFLICT:\s*/, "") });
        return;
      }
      if (msg.startsWith("UNAUTHORIZED:")) {
        res.status(401).json({ error: msg.replace(/^UNAUTHORIZED:\s*/, "") });
        return;
      }
      res.status(500).json({ error: msg });
    }
  });

  app.post("/api/auth/logout", (req, res) => {
    auth.revokeBearerHeader(req.headers.authorization);
    res.json({ ok: true });
  });

  // --- Auth gate for all non-auth API routes -------------------------------

  const requireAuth = (req: Request, res: Response, next: NextFunction) => {
    const payload = auth.verifyBearerHeader(req.headers.authorization);
    if (!payload) {
      res.status(401).json({ error: "Authentication required." });
      return;
    }
    next();
  };

  app.use("/api", (req, res, next) => {
    if (req.path.startsWith("/auth/")) {
      next();
      return;
    }
    requireAuth(req, res, next);
  });

  // --- Protected scientific API endpoints ----------------------------------

  app.get("/api/status", (_req, res) => {
    const hasKey = Boolean((process.env.GEMINI_API_KEY ?? "").trim());
    const defaultModel = (process.env.GEMINI_MODEL ?? "").trim() || "gemini-3.5-flash-lite";
    const testbed = getNiFeTestbedSpec();
    res.json({
      has_gemini_key: hasKey,
      default_model: defaultModel,
      testbed,
    });
  });

  app.get("/api/campaigns", (_req, res) => {
    const campaigns = db.listCampaigns().map((c) => ({
      ...c,
      scenario_id: c.status === "active" ? null : c.scenario_id,
    }));
    res.json({ campaigns });
  });

  // Opt in on the existing authenticated POST. Plain JSON callers retain the
  // original HTTP contract. No run IDs, access tokens or seeds in a public feed.
  function campaignResponse(req: Request, res: Response) {
    let unsubscribe: (() => void) | undefined;
    const stream = req.get("Accept") === "application/x-ndjson";
    function watch(cid: string) {
      if (!stream) return;
      res.setHeader("Content-Type", "application/x-ndjson");
      res.setHeader("X-Accel-Buffering", "no");
      res.setHeader("Cache-Control", "no-store, no-transform");
      let waitingForDrain = false;
      const publish = () => {
        if (res.destroyed || res.writableEnded || waitingForDrain) return;
        if (res.writableNeedDrain) {
          waitingForDrain = true;
          res.once("drain", () => {
            waitingForDrain = false;
            publish();
          });
          return;
        }
        const cfg = db.getCampaign(cid);
        if (!cfg) return;
        const hypotheses = db.getLatestHypotheses(cid);
        const evidence = db.listEvidence(cid);
        const requests = db.listExperimentRequests(cid);
        const integrationResults = db.listIntegrationResults(cid);
        const proxyEvIds = new Set(
          evidence.filter((e) => e.is_proxy_only || e.is_control).map((e) => e.evidence_id)
        );
        const claimUpdates = hypotheses.map((h) =>
          evaluateAdmissibleClaimUpdate({
            hypothesisId: h.hypothesis_id,
            hypothesis: h,
            allIntegrations: integrationResults,
            proxyEvidenceIds: proxyEvIds,
          })
        );
        const questionState = deriveScientificQuestionState({
          campaign: cfg,
          hypotheses,
          evidence,
          requests,
          integrations: integrationResults,
        });
        // Only public scientific outputs. Never serialize provider state, prompts,
        // uploaded files, raw request payloads, or unfiltered error messages.
        const frame = {
          campaign: { ...cfg, scenario_id: null },
          focused_hypothesis_ids: orchestrators.get(`${cid}::${cfg.model_id}`)?.getState().focused_hypothesis_ids ?? [],
          hypotheses,
          evidence: evidence.map(({ raw_metadata, ...record }) => record),
          integration_results: integrationResults,
          claim_updates: claimUpdates,
          question_state: questionState,
          interpretation_events: db.listInterpretationEvents(cid),
          runtime_events: db.listRuntimeEvents(cid).map(({ payload, ...event }) => event),
          llm_calls: db.listLlmCalls(cid).map(({ error_message, ...call }) => call),
        };
        res.write(JSON.stringify({ progress: frame }) + "\n");
      };
      unsubscribe = db.observeCampaign(cid, publish);
      res.once("close", unsubscribe);
      publish();
    }
    function finish(status: number, data: object) {
      unsubscribe?.();
      if (res.destroyed || res.writableEnded) return;
      if (res.headersSent) {
        res.end(JSON.stringify({ status, data }) + "\n");
      } else {
        res.status(status).json(data);
      }
    }
    return { watch, finish };
  }

  app.post("/api/campaigns", async (req, res) => {
    const { watch, finish } = campaignResponse(req, res);
    let createdCampaignId: string | null = null;
    try {
      const body = req.body ?? {};
      const testbed = getNiFeTestbedSpec();
      const providerType = String(body.provider_type || "simulator") as ProviderType;
      if (!ALLOWED_PROVIDERS.has(providerType)) {
        throw new RequestValidationError(`Unsupported provider_type '${providerType}'.`);
      }

      if (body.scenario_id !== undefined && body.scenario_id !== null && String(body.scenario_id).trim() !== "") {
        throw new RequestValidationError(
          "Scenario selection is restricted to benchmarking; normal discovery campaigns automatically initialize a hidden physical environment."
        );
      }
      const scenarioId = null;

      const modelId = String(body.model_id || process.env.GEMINI_MODEL || "gemini-3.5-flash-lite").trim();
      if (!ALLOWED_MODEL_RE.test(modelId)) {
        throw new RequestValidationError("Invalid model_id format.");
      }

      const costBudget = assertFiniteInRange(body.cost_budget ?? 12.0, "cost_budget", 1, 50);
      const timeBudget = assertFiniteInRange(body.time_budget ?? 16.0, "time_budget", 1, 100);
      const maxCycles = assertFiniteInRange(body.max_cycles ?? 3, "max_cycles", 1, 12, true);

      const question = String(body.scientific_question || "").trim();
      if (!question || question.length > 2000) {
        throw new RequestValidationError(
          "Scientific question is required and must be at most 2000 characters."
        );
      }

      let replayRows: Array<Record<string, unknown>> = [];
      if (providerType === "historical_replay") {
        if (!body.replay_file || typeof body.replay_file.content !== "string" || !body.replay_file.content) {
          throw new RequestValidationError("Upload a CSV or JSON replay file first.");
        }
        if (body.replay_file.content.length > 500_000) {
          throw new RequestValidationError("Replay file exceeds 500 KB text limit.");
        }
        const fname = String(body.replay_file.name || "").toLowerCase();
        const fmt = fname.endsWith(".csv") ? "csv" : "json";
        replayRows = parseEvidenceCsvOrJson(body.replay_file.content, fmt);
      }

      if (body.literature_file && body.literature_file.content !== undefined) {
        if (typeof body.literature_file.content !== "string") {
          throw new RequestValidationError("Literature file content must be plain text.");
        }
        if (Buffer.byteLength(body.literature_file.content,"utf8") > 40_000) {
          throw new RequestValidationError("Literature file exceeds the 40 KB UTF-8 pilot input limit.");
        }
      }

      const cfg = createCampaignConfig({
        scientific_question: question,
        testbed_id: testbed.testbed_id,
        provider_type: providerType,
        scenario_id: scenarioId,
        model_id: modelId,
        total_cost_budget: costBudget,
        total_time_budget_hr: timeBudget,
        remaining_cost_budget: costBudget,
        remaining_time_budget_hr: timeBudget,
        max_cycles: maxCycles,
      });

      const campaignCallLimit = Math.min(16, cfg.max_cycles * 2 + 5);
      const llm = buildLlm(cfg.model_id, campaignCallLimit);
      db.createCampaign(cfg);
      createdCampaignId = cfg.campaign_id;
      activeCampaignLocks.add(cfg.campaign_id);
      watch(cfg.campaign_id);

      if (providerType === "simulator") {
        const seed = options?.generateEnvironmentSeed
          ? options.generateEnvironmentSeed()
          : crypto.randomInt(1, 2_147_483_647);
        const sampledEnv = samplePhysicalEnvironment(seed);
        simStateStore.saveHiddenEnvironment(cfg.campaign_id, sampledEnv);
      }

      getOrBuildProvider(cfg, replayRows);
      db.logRuntimeEvent({
        campaign_id: cfg.campaign_id, cycle_number: 1, node_name: "provider",
        event_type: "provider_ready", timestamp_utc: new Date().toISOString(), payload: {},
        message: providerType === "simulator" ? "Hidden simulation environment initialized" : "Evidence provider connected",
      });

      const documents: Array<[string,string]> = body.literature_file?.content
        ? [[String(body.literature_file.name || "literature.txt").slice(0,120),String(body.literature_file.content)]]
        : [];
      const orch = getOrBuildOrchestrator(cfg,documents,llm);
      const state = await orch.invokeStart();

      finish(200, {
        campaign_id: cfg.campaign_id,
        pending_interrupt: state.pending_interrupt,
      });
    } catch (err) {
      if (createdCampaignId) {
        const cfg = db.getCampaign(createdCampaignId);
        if (cfg && cfg.status === "active" && db.listEvidence(createdCampaignId).length === 0) {
          cfg.status = "error";
          cfg.resolution_summary = err instanceof Error ? err.message : String(err);
          db.updateCampaign(cfg);
        }
      }
      if (err instanceof RequestValidationError || err instanceof MissingCredentialsError) {
        finish(400, { error: err.message });
        return;
      }
      if (err instanceof GeminiQuotaError) {
        finish(429, { error: err.message });
        return;
      }
      if (err instanceof SchemaValidationError) {
        finish(502, { error: err.message });
        return;
      }
      const msg = err instanceof Error ? err.message : String(err);
      finish(500, { error: `Campaign failed to start: ${msg}` });
    } finally {
      if (createdCampaignId) activeCampaignLocks.delete(createdCampaignId);
    }
  });

  function buildCampaignLedger(cid: string, revealRequested: boolean) {
    const cfg = db.getCampaign(cid);
    if (!cfg) return null;
    const key = `${cfg.campaign_id}::${cfg.model_id}`;
    const orch = orchestrators.get(key);
    const state = orch?.getState();

    // Never reveal hidden physical parameters, scenario identity, or ground truth while campaign is still active
    const canReveal = cfg.provider_type === "simulator" && cfg.status !== "active" && revealRequested;
    const revealedEnvironment = canReveal ? simStateStore.loadHiddenEnvironment(cid) : null;
    const revealedScenario =
      canReveal && cfg.scenario_id && HIDDEN_SCENARIOS[cfg.scenario_id]
        ? {
            scenario_id: cfg.scenario_id,
            description: HIDDEN_SCENARIOS[cfg.scenario_id].description,
            ground_truth_label: SCENARIO_GROUND_TRUTH[cfg.scenario_id]?.ground_truth_label ?? "",
          }
        : null;

    const safeCfg = {
      ...cfg,
      scenario_id: canReveal ? cfg.scenario_id : null,
    };

    const latestHypotheses = db.getLatestHypotheses(cid);
    const evidenceRecords = db.listEvidence(cid);
    const requestRecords = db.listExperimentRequests(cid);
    const integrationResults = db.listIntegrationResults(cid);
    const proxyEvIds = new Set(
      evidenceRecords.filter((e) => e.is_proxy_only || e.is_control).map((e) => e.evidence_id)
    );
    const claimUpdates = latestHypotheses.map((h) =>
      evaluateAdmissibleClaimUpdate({
        hypothesisId: h.hypothesis_id,
        hypothesis: h,
        allIntegrations: integrationResults,
        proxyEvidenceIds: proxyEvIds,
      })
    );
    const executedCounts: Record<string, number> = {};
    let executedTotal = 0;
    for (const r of requestRecords) {
      if (r.approval_status === "executed") {
        executedCounts[r.protocol_id] = (executedCounts[r.protocol_id] ?? 0) + 1;
        executedTotal += 1;
      }
    }
    const questionState = deriveScientificQuestionState({
      campaign: safeCfg,
      hypotheses: latestHypotheses,
      evidence: evidenceRecords,
      requests: requestRecords,
      integrations: integrationResults,
    });
    const remainingCycles =
      cfg.status !== "active" ? 0 : Math.max(0, safeCfg.max_cycles - executedTotal);
    const experimentPlan = buildExperimentPlan({
      scientificQuestion: safeCfg.scientific_question,
      testbed: getNiFeTestbedSpec(),
      evidenceHistory: evidenceRecords,
      requests: requestRecords,
      executedProtocolCounts: executedCounts,
      remainingCost: safeCfg.remaining_cost_budget,
      remainingTimeHr: safeCfg.remaining_time_budget_hr,
      remainingCycles,
      maxCycles: safeCfg.max_cycles,
      costBudgetTotal: safeCfg.total_cost_budget,
      timeBudgetTotal: safeCfg.total_time_budget_hr,
    });

    const evReqIds = new Set(evidenceRecords.map((e) => e.request_id));
    let pendingInterrupt = state?.pending_interrupt ?? null;
    if (!state && cfg.status === "active") {
      const pendingReq = [...requestRecords].reverse().find((r) => r.approval_status === "pending");
      if (pendingReq) {
        const frozen = db.getFrozenPredictionsForRequest(cid, pendingReq.request_id, pendingReq.prediction_version);
        pendingInterrupt = {
          type: "experiment_approval",
          campaign_id: cid,
          cycle_number: pendingReq.cycle_number,
          request: { ...pendingReq },
          frozen_predictions: frozen.map((f) => ({ ...f })),
        };
      } else {
        const awaitingManual = [...requestRecords]
          .reverse()
          .find((r) => r.approval_status === "approved" && !evReqIds.has(r.request_id));
        if (awaitingManual) {
          pendingInterrupt = {
            type: "manual_evidence_required",
            campaign_id: cid,
            cycle_number: awaitingManual.cycle_number,
            request: { ...awaitingManual },
          };
        }
      }
    }

    return {
      cfg,
      safeCfg,
      state,
      revealedEnvironment,
      revealedScenario,
      pendingInterrupt,
      latestHypotheses,
      evidenceRecords,
      requestRecords,
      integrationResults,
      claimUpdates,
      questionState: { ...questionState, experiment_plan: experimentPlan },
      experimentPlan,
    };
  }

  app.get("/api/campaigns/:id", (req, res) => {
    const cid = req.params.id;
    const ledger = buildCampaignLedger(cid, req.query.reveal === "true");
    if (!ledger) {
      res.status(404).json({ error: `Campaign '${cid}' not found.` });
      return;
    }

    res.json({
      campaign: ledger.safeCfg,
      revealed_environment: ledger.revealedEnvironment,
      revealed_scenario: ledger.revealedScenario,
      pending_interrupt: ledger.pendingInterrupt,
      pause: ledger.state?.pause
        ? { ...ledger.state.pause, retry_after_ms: Math.max(0, ledger.state.pause.retry_at - Date.now()) }
        : null,
      focused_hypothesis_ids: ledger.state?.focused_hypothesis_ids ?? [],
      shortlisted_protocol_ids: ledger.state?.shortlisted_protocol_ids ?? [],
      hypotheses: ledger.latestHypotheses,
      hypothesis_history: db.getHypothesisHistory(cid),
      evidence: ledger.evidenceRecords,
      frozen_predictions: db.listFrozenPredictions(cid),
      integration_results: ledger.integrationResults,
      claim_updates: ledger.claimUpdates,
      question_state: ledger.questionState,
      experiment_plan: ledger.experimentPlan,
      interpretation_events: db.listInterpretationEvents(cid),
      runtime_events: db.listRuntimeEvents(cid),
      llm_calls: db.listLlmCalls(cid),
      documents: db.getCampaignDocumentExtracts(cid),
    });
  });

  app.get("/api/campaigns/:id/export", (req, res) => {
    const cid = req.params.id;
    const ledger = buildCampaignLedger(cid, true);
    if (!ledger) {
      res.status(404).json({ error: `Campaign '${cid}' not found.` });
      return;
    }
    const payload = {
      campaign: ledger.safeCfg,
      revealed_environment: ledger.revealedEnvironment,
      hypotheses_latest: ledger.latestHypotheses,
      hypothesis_history: db.getHypothesisHistory(cid),
      experiment_requests: ledger.requestRecords,
      frozen_predictions: db.listFrozenPredictions(cid),
      evidence_records: ledger.evidenceRecords,
      integration_results: ledger.integrationResults,
      claim_updates: ledger.claimUpdates,
      question_state: ledger.questionState,
      experiment_plan: ledger.experimentPlan,
      interpretation_events: db.listInterpretationEvents(cid),
      runtime_events: db.listRuntimeEvents(cid),
      llm_calls: db.listLlmCalls(cid),
      document_extracts: db.getCampaignDocumentExtracts(cid),
    };
    res.setHeader("Content-Disposition", `attachment; filename="discovery_audit_${cid}.json"`);
    res.json(payload);
  });

  app.post("/api/campaigns/:id/resume", async (req, res) => {
    const { watch, finish } = campaignResponse(req, res);
    const cid = req.params.id;
    if (activeCampaignLocks.has(cid)) {
      finish(409, { error: `Campaign '${cid}' already has an operation in progress.` });
      return;
    }

    activeCampaignLocks.add(cid);
    try {
      const cfg = db.getCampaign(cid);
      if (!cfg) {
        finish(404, { error: `Campaign '${cid}' not found.` });
        return;
      }
      if (cfg.status !== "active") {
        finish(409, { error: `Campaign '${cid}' is already terminated (${cfg.status}).` });
        return;
      }

      const body = req.body ?? {};
      const provider = getOrBuildProvider(cfg);
      if (body.manual_row && provider instanceof ManualUploadProvider) {
        const row = body.manual_row as Record<string, unknown>;
        provider.submitForRequest(String(row.request_id || ""), row);
      }

      const orch = getOrBuildOrchestrator(cfg);
      const resumePayload = (body.payload as Record<string, unknown>) ?? body;
      watch(cid);
      const state = await orch.invokeResume(resumePayload);

      finish(200, {
        campaign_id: cid,
        pending_interrupt: state.pending_interrupt,
      });
    } catch (err) {
      if (err instanceof RequestValidationError || err instanceof MissingCredentialsError) {
        finish(400, { error: err.message });
        return;
      }
      if (err instanceof GeminiQuotaError) {
        finish(429, { error: err.message });
        return;
      }
      if (err instanceof SchemaValidationError) {
        finish(502, { error: err.message });
        return;
      }
      const msg = err instanceof Error ? err.message : String(err);
      finish(500, { error: `Failed to resume campaign: ${msg}` });
    } finally {
      activeCampaignLocks.delete(cid);
    }
  });

  app.get("/api/benchmarks", (_req, res) => {
    res.json({
      runs: db.listBenchmarkRuns(),
      benchmark_scenarios: Object.keys(HIDDEN_SCENARIOS),
    });
  });

  app.post("/api/benchmarks/run", async (req, res) => {
    if (benchmarkInProgress) {
      res.status(429).json({ error: "A benchmark suite run is already in progress." });
      return;
    }

    benchmarkInProgress = true;
    try {
      const body = req.body ?? {};
      const rawScenarios: string[] = Array.isArray(body.scenarios)
        ? body.scenarios.map((s: unknown) => String(s))
        : [];
      const scenarios: string[] = Array.from(new Set(rawScenarios));
      if (scenarios.length === 0) {
        throw new RequestValidationError("Select at least one scenario.");
      }
      for (const sid of scenarios) {
        if (!(sid in HIDDEN_SCENARIOS)) {
          throw new RequestValidationError(`Unknown benchmark scenario '${sid}'.`);
        }
      }

      const costBudget = assertFiniteInRange(body.cost_budget ?? 12.0, "cost_budget", 4, 30);
      const timeBudget = assertFiniteInRange(body.time_budget_hr ?? 16.0, "time_budget_hr", 4, 40);
      const includeLlm = Boolean(body.include_llm);

      if (includeLlm) throw new RequestValidationError("Live batch benchmarking is disabled in quota-safe pilot mode. Use individual campaigns or the offline fixed-design benchmark.");
      const llm = null;
      const newRuns = await runBenchmarkSuite({
        db,
        llm,
        scenarios,
        costBudget,
        timeBudgetHr: timeBudget,
      });
      res.json({ new_runs: newRuns, runs: db.listBenchmarkRuns() });
    } catch (err) {
      if (err instanceof RequestValidationError || err instanceof MissingCredentialsError) {
        res.status(400).json({ error: err.message });
        return;
      }
      if (err instanceof GeminiQuotaError) {
        res.status(429).json({ error: err.message });
        return;
      }
      if (err instanceof SchemaValidationError) {
        res.status(502).json({ error: err.message });
        return;
      }
      const msg = err instanceof Error ? err.message : String(err);
      res.status(500).json({ error: msg });
    } finally {
      benchmarkInProgress = false;
    }
  });

  return { app, db, simStateStore, usageLimiter, auth };
}

async function startServer(): Promise<void> {
  const { app } = createApp({usageLimiter:new GeminiUsageLimiter({
    stateFile:process.env.GEMINI_USAGE_FILE || path.resolve(process.cwd(), ".discovery-gemini-usage.json"),
  })});

  if (process.env.NODE_ENV === "production") {
    const distDir = path.resolve(process.cwd(), "dist");
    app.use(express.static(distDir));
    app.use((req, res, next) => {
      if (req.method !== "GET" || req.path.startsWith("/api/")) {
        next();
        return;
      }
      res.sendFile(path.join(distDir, "index.html"));
    });
  } else {
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  }

  const port = Number(process.env.PORT || 3000);
  app.listen(port, "0.0.0.0", () => {
    console.log(`Materials Discovery Orchestrator listening on http://0.0.0.0:${port}`);
  });
}

const isMainEntry =
  typeof process.argv[1] === "string" &&
  import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href;

if (isMainEntry) {
  startServer().catch((err) => {
    console.error("Failed to start server:", err);
    process.exit(1);
  });
}
