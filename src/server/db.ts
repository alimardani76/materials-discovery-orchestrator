import {
  type BenchmarkRun,
  type CachedDocumentExtract,
  type CampaignConfig,
  type EvidenceRecord,
  type ExperimentRequest,
  type FrozenPrediction,
  type HypothesisRecord,
  type IntegrationResult,
  type InterpretationEvent,
  type RevealedEnvironment,
  type RuntimeEvent,
  utcNowIso,
} from "./schemas.ts";

export interface LLMCallLogEntry {
  cycle_number: number;
  role: string;
  model_id: string;
  prompt_hash: string;
  input_tokens: number | null;
  output_tokens: number | null;
  thought_tokens?: number | null;
  total_tokens?: number | null;
  latency_ms: number;
  status: string;
  error_message: string | null;
  timestamp_utc: string;
}

/**
 * In-memory provenance-tracked store preserving append-only semantics,
 * idempotency locks, and atomic execution accounting without native SQLite addons.
 */
export class ScientificMemoryDB {
  private campaigns = new Map<string, CampaignConfig>();
  private hypotheses = new Map<string, HypothesisRecord[]>(); // key: `${campaignId}::${hypothesisId}`
  private experimentRequests = new Map<string, ExperimentRequest>(); // key: requestId
  private executedRequests = new Set<string>(); // key: `${campaignId}::${requestId}`
  private frozenPredictions: FrozenPrediction[] = [];
  private evidenceRecords: EvidenceRecord[] = [];
  private integrationResults = new Map<string, IntegrationResult>(); // key: integrationId
  private interpretationEvents: InterpretationEvent[] = [];
  private docExtractionCache = new Map<string, CachedDocumentExtract>(); // key: `${sha}::${model}::${promptHash}`
  private campaignDocuments = new Map<string, string[]>(); // campaignId -> cacheKeys
  private llmCallLog: Array<LLMCallLogEntry & { campaign_id: string | null }> = [];
  private observers = new Map<string, () => void>();

  // One authenticated operation per campaign. A closed reader must never stop a run.
  observeCampaign(id: string, notify: () => void): () => void {
    this.observers.set(id, notify);
    return () => {
      if (this.observers.get(id) === notify) this.observers.delete(id);
    };
  }

  private runtimeEvents: RuntimeEvent[] = [];
  private benchmarkRuns: BenchmarkRun[] = [];
  private adminPasscodeHash: string | null = null;

  getAdminPasscodeHash(): string | null {
    return this.adminPasscodeHash;
  }

  claimAdminPasscodeHash(hash: string): boolean {
    if (this.adminPasscodeHash !== null) {
      return false;
    }
    this.adminPasscodeHash = hash;
    return true;
  }

  close(): void {
    // No-op for in-memory store
  }

  // --- Campaigns -----------------------------------------------------------

  createCampaign(cfg: CampaignConfig): void {
    if (this.campaigns.has(cfg.campaign_id)) {
      throw new Error(`Campaign '${cfg.campaign_id}' already exists.`);
    }
    this.campaigns.set(cfg.campaign_id, structuredClone(cfg));
  }

  getCampaign(campaignId: string): CampaignConfig | null {
    const found = this.campaigns.get(campaignId);
    return found ? structuredClone(found) : null;
  }

  listCampaigns(): CampaignConfig[] {
    return Array.from(this.campaigns.values())
      .map((c) => structuredClone(c))
      .sort((a, b) => b.created_at_utc.localeCompare(a.created_at_utc));
  }

  updateCampaign(cfg: CampaignConfig): void {
    if (!this.campaigns.has(cfg.campaign_id)) {
      throw new Error(`Unknown campaign_id: ${cfg.campaign_id}`);
    }
    const updated = structuredClone(cfg);
    updated.updated_at_utc = utcNowIso();
    this.campaigns.set(cfg.campaign_id, updated);
  }

  deductBudget(campaignId: string, cost: number, durationHr: number): CampaignConfig {
    const cfg = this.getCampaign(campaignId);
    if (!cfg) {
      throw new Error(`Unknown campaign_id: ${campaignId}`);
    }
    cfg.remaining_cost_budget = Math.max(0.0, Math.round((cfg.remaining_cost_budget - cost) * 1e6) / 1e6);
    cfg.remaining_time_budget_hr = Math.max(
      0.0,
      Math.round((cfg.remaining_time_budget_hr - durationHr) * 1e6) / 1e6
    );
    this.updateCampaign(cfg);
    return cfg;
  }

  // --- Hypotheses (append-only versioned) ----------------------------------

  appendHypothesis(hyp: HypothesisRecord): HypothesisRecord {
    const key = `${hyp.campaign_id}::${hyp.hypothesis_id}`;
    const versions = this.hypotheses.get(key) ?? [];
    const nextV = versions.length > 0 ? Math.max(...versions.map((v) => v.version)) + 1 : 1;
    const persisted: HypothesisRecord = {
      ...structuredClone(hyp),
      version: nextV,
      timestamp_utc: utcNowIso(),
    };
    versions.push(persisted);
    this.hypotheses.set(key, versions);
    return structuredClone(persisted);
  }

  getLatestHypotheses(campaignId: string): HypothesisRecord[] {
    const latest: HypothesisRecord[] = [];
    for (const [key, versions] of this.hypotheses.entries()) {
      if (!key.startsWith(`${campaignId}::`) || versions.length === 0) continue;
      const top = versions.reduce((a, b) => (b.version > a.version ? b : a));
      latest.push(structuredClone(top));
    }
    return latest.sort((a, b) => a.hypothesis_id.localeCompare(b.hypothesis_id));
  }

  getHypothesisHistory(campaignId: string, hypothesisId?: string): HypothesisRecord[] {
    const out: HypothesisRecord[] = [];
    for (const [key, versions] of this.hypotheses.entries()) {
      if (!key.startsWith(`${campaignId}::`)) continue;
      if (hypothesisId && key !== `${campaignId}::${hypothesisId}`) continue;
      for (const v of versions) {
        out.push(structuredClone(v));
      }
    }
    if (hypothesisId) {
      return out.sort((a, b) => a.version - b.version);
    }
    return out.sort(
      (a, b) =>
        a.cycle_updated - b.cycle_updated ||
        a.hypothesis_id.localeCompare(b.hypothesis_id) ||
        a.version - b.version
    );
  }

  // --- Experiment requests & idempotency lock ------------------------------

  saveExperimentRequest(req: ExperimentRequest): void {
    this.experimentRequests.set(req.request_id, structuredClone(req));
  }

  getExperimentRequest(requestId: string): ExperimentRequest | null {
    const found = this.experimentRequests.get(requestId);
    return found ? structuredClone(found) : null;
  }

  listExperimentRequests(campaignId: string): ExperimentRequest[] {
    return Array.from(this.experimentRequests.values())
      .filter((r) => r.campaign_id === campaignId)
      .map((r) => structuredClone(r))
      .sort(
        (a, b) =>
          a.cycle_number - b.cycle_number ||
          a.run_order - b.run_order ||
          a.created_at_utc.localeCompare(b.created_at_utc)
      );
  }

  getNextRunOrder(campaignId: string): number {
    let maxRo = 0;
    for (const ev of this.evidenceRecords) {
      if (ev.campaign_id === campaignId && ev.run_order > maxRo) {
        maxRo = ev.run_order;
      }
    }
    return maxRo + 1;
  }

  claimExperimentExecution(campaignId: string, requestId: string): boolean {
    const key = `${campaignId}::${requestId}`;
    if (this.executedRequests.has(key)) {
      return false;
    }
    this.executedRequests.add(key);
    return true;
  }

  isRequestExecuted(campaignId: string, requestId: string): boolean {
    return this.executedRequests.has(`${campaignId}::${requestId}`);
  }

  releaseExecutionClaimOnError(campaignId: string, requestId: string): void {
    const hasEvidence = this.evidenceRecords.some(
      (ev) => ev.campaign_id === campaignId && ev.request_id === requestId
    );
    if (!hasEvidence) {
      this.executedRequests.delete(`${campaignId}::${requestId}`);
    }
  }

  // --- Frozen predictions (append-only) ------------------------------------

  appendFrozenPredictions(preds: FrozenPrediction[]): void {
    for (const p of preds) {
      this.frozenPredictions.push(structuredClone(p));
    }
  }

  getFrozenPredictionsForRequest(
    campaignId: string,
    requestId: string,
    predictionVersion?: number
  ): FrozenPrediction[] {
    const matching = this.frozenPredictions.filter(
      (p) => p.campaign_id === campaignId && p.request_id === requestId
    );
    if (matching.length === 0) return [];
    const targetVersion =
      predictionVersion ?? Math.max(...matching.map((p) => p.prediction_version));
    return matching
      .filter((p) => p.prediction_version === targetVersion)
      .map((p) => structuredClone(p))
      .sort((a, b) => a.hypothesis_id.localeCompare(b.hypothesis_id));
  }

  listFrozenPredictions(campaignId: string): FrozenPrediction[] {
    return this.frozenPredictions
      .filter((p) => p.campaign_id === campaignId)
      .map((p) => structuredClone(p))
      .sort((a, b) => a.created_at_utc.localeCompare(b.created_at_utc));
  }

  // --- Evidence records (immutable) ----------------------------------------

  appendEvidence(ev: EvidenceRecord): void {
    this.evidenceRecords.push(structuredClone(ev));
  }

  recordExecution(req: ExperimentRequest, ev: EvidenceRecord): void {
    if (ev.campaign_id !== req.campaign_id || ev.request_id !== req.request_id) {
      throw new Error("Provider observation does not belong to the approved request.");
    }
    const alreadyExists = this.evidenceRecords.some(
      (item) => item.campaign_id === req.campaign_id && item.request_id === req.request_id
    );
    if (alreadyExists) {
      return;
    }
    const cfg = this.getCampaign(req.campaign_id);
    if (!cfg) {
      throw new Error(`Unknown campaign_id: ${req.campaign_id}`);
    }

    this.appendEvidence(ev);
    const executed: ExperimentRequest = {
      ...structuredClone(req),
      approval_status: "executed",
    };
    this.saveExperimentRequest(executed);

    const cost = ev.actual_cost > 0 ? ev.actual_cost : req.expected_cost;
    const time = ev.actual_duration_hr > 0 ? ev.actual_duration_hr : req.expected_duration_hr;
    cfg.remaining_cost_budget = Math.max(0.0, Math.round((cfg.remaining_cost_budget - cost) * 1e6) / 1e6);
    cfg.remaining_time_budget_hr = Math.max(
      0.0,
      Math.round((cfg.remaining_time_budget_hr - time) * 1e6) / 1e6
    );
    this.updateCampaign(cfg);
    req.approval_status = "executed";
  }

  getEvidenceForRequest(campaignId: string, requestId: string): EvidenceRecord | null {
    const matches = this.evidenceRecords
      .filter((e) => e.campaign_id === campaignId && e.request_id === requestId)
      .sort((a, b) => b.timestamp_utc.localeCompare(a.timestamp_utc));
    return matches[0] ? structuredClone(matches[0]) : null;
  }

  listEvidence(campaignId: string): EvidenceRecord[] {
    return this.evidenceRecords
      .filter((e) => e.campaign_id === campaignId)
      .map((e) => structuredClone(e))
      .sort((a, b) => a.run_order - b.run_order || a.timestamp_utc.localeCompare(b.timestamp_utc));
  }

  getRelevantEvidence(
    campaignId: string,
    maxRecent = 4,
    maxFlagged = 3
  ): EvidenceRecord[] {
    const all = this.listEvidence(campaignId);
    const baselines = all.slice(0, 2);
    const flagged = all
      .filter((e) => e.control_passed === false || e.quality_flags.length > 0)
      .slice(-maxFlagged);
    const recent = all.slice(-maxRecent);

    const selected = new Map<string, EvidenceRecord>();
    for (const ev of [...baselines, ...flagged, ...recent]) {
      selected.set(ev.evidence_id, ev);
    }
    return Array.from(selected.values()).sort(
      (a, b) => a.run_order - b.run_order || a.timestamp_utc.localeCompare(b.timestamp_utc)
    );
  }

  // --- Integration results & interpretation events -------------------------

  appendIntegrationResults(results: IntegrationResult[]): void {
    for (const r of results) {
      if (!this.integrationResults.has(r.integration_id)) {
        this.integrationResults.set(r.integration_id, structuredClone(r));
      }
    }
  }

  listIntegrationResults(campaignId: string, cycleNumber?: number): IntegrationResult[] {
    return Array.from(this.integrationResults.values())
      .filter(
        (r) =>
          r.campaign_id === campaignId &&
          (cycleNumber === undefined || r.cycle_number === cycleNumber)
      )
      .map((r) => structuredClone(r))
      .sort((a, b) => a.cycle_number - b.cycle_number || a.hypothesis_id.localeCompare(b.hypothesis_id));
  }

  appendInterpretationEvent(evt: InterpretationEvent): void {
    this.interpretationEvents.push(structuredClone(evt));
  }

  listInterpretationEvents(campaignId: string): InterpretationEvent[] {
    return this.interpretationEvents
      .filter((e) => e.campaign_id === campaignId)
      .map((e) => structuredClone(e))
      .sort((a, b) => a.cycle_number - b.cycle_number || a.timestamp_utc.localeCompare(b.timestamp_utc));
  }

  // --- Document extraction cache -------------------------------------------

  private docKey(docSha256: string, modelId: string, promptHash: string): string {
    return `${docSha256}::${modelId}::${promptHash}`;
  }

  getCachedExtraction(
    docSha256: string,
    modelId: string,
    promptHash: string
  ): CachedDocumentExtract | null {
    const found = this.docExtractionCache.get(this.docKey(docSha256, modelId, promptHash));
    return found ? structuredClone(found) : null;
  }

  saveCachedExtraction(extract: CachedDocumentExtract): void {
    const key = this.docKey(extract.doc_sha256, extract.model_id, extract.prompt_hash);
    this.docExtractionCache.set(key, structuredClone(extract));
  }

  linkDocumentToCampaign(campaignId: string, extract: CachedDocumentExtract): void {
    const key = this.docKey(extract.doc_sha256, extract.model_id, extract.prompt_hash);
    const list = this.campaignDocuments.get(campaignId) ?? [];
    if (!list.includes(key)) {
      list.push(key);
      this.campaignDocuments.set(campaignId, list);
    }
  }

  getCampaignDocumentExtracts(campaignId: string): CachedDocumentExtract[] {
    const keys = this.campaignDocuments.get(campaignId) ?? [];
    const out: CachedDocumentExtract[] = [];
    for (const k of keys) {
      const ext = this.docExtractionCache.get(k);
      if (ext) out.push(structuredClone(ext));
    }
    return out;
  }

  // --- Telemetry, runtime events & benchmarks ------------------------------

  logLlmCall(entry: {
    campaign_id: string | null;
    cycle_number: number;
    role: string;
    model_id: string;
    prompt_hash: string;
    input_tokens: number | null;
    output_tokens: number | null;
  thought_tokens?: number | null;
  total_tokens?: number | null;
    latency_ms: number;
    status: string;
    error_message?: string | null;
  }): void {
    this.llmCallLog.push({
      campaign_id: entry.campaign_id,
      cycle_number: entry.cycle_number,
      role: entry.role,
      model_id: entry.model_id,
      prompt_hash: entry.prompt_hash,
      input_tokens: entry.input_tokens,
      output_tokens: entry.output_tokens,
      thought_tokens: entry.thought_tokens ?? null,
      total_tokens: entry.total_tokens ?? null,
      latency_ms: entry.latency_ms,
      status: entry.status,
      error_message: entry.error_message ?? null,
      timestamp_utc: utcNowIso(),
    });
    if (entry.campaign_id) this.observers.get(entry.campaign_id)?.();
  }

  countLlmCalls(campaignId: string, cycleNumber?: number): number {
    return this.llmCallLog.filter(
      (c) =>
        c.campaign_id === campaignId &&
        c.status === "ok" &&
        (cycleNumber === undefined || c.cycle_number === cycleNumber)
    ).length;
  }

  listLlmCalls(campaignId: string): LLMCallLogEntry[] {
    return this.llmCallLog
      .filter((c) => c.campaign_id === campaignId)
      .map(({ campaign_id: _cid, ...rest }) => structuredClone(rest));
  }

  logRuntimeEvent(event: RuntimeEvent): void {
    this.runtimeEvents.push(structuredClone(event));
    this.observers.get(event.campaign_id)?.();
  }

  listRuntimeEvents(campaignId: string): RuntimeEvent[] {
    return this.runtimeEvents
      .filter((e) => e.campaign_id === campaignId)
      .map((e) => structuredClone(e));
  }

  saveBenchmarkRun(run: BenchmarkRun): void {
    this.benchmarkRuns.push(structuredClone(run));
  }

  listBenchmarkRuns(scenarioId?: string): BenchmarkRun[] {
    return this.benchmarkRuns
      .filter((r) => !scenarioId || r.scenario_id === scenarioId)
      .map((r) => structuredClone(r))
      .sort((a, b) => b.timestamp_utc.localeCompare(a.timestamp_utc));
  }
}

/**
 * Persists hidden simulator physics state separately from scientific memory.
 */
export class SimulatorStateStore {
  private states = new Map<string, { scenario_id: string; state: Record<string, unknown>; updated_at_utc: string }>();
  private hiddenEnvironments = new Map<string, RevealedEnvironment>();

  saveHiddenEnvironment(campaignId: string, env: RevealedEnvironment): void {
    if (this.hiddenEnvironments.has(campaignId)) {
      throw new Error(`Hidden physical environment for campaign '${campaignId}' is already frozen.`);
    }
    const copy = structuredClone(env);
    Object.freeze(copy.parameters);
    this.hiddenEnvironments.set(campaignId, copy);
  }

  loadHiddenEnvironment(campaignId: string): RevealedEnvironment | null {
    const found = this.hiddenEnvironments.get(campaignId);
    if (!found) return null;
    const copy = structuredClone(found);
    Object.freeze(copy.parameters);
    return copy;
  }

  saveState(campaignId: string, scenarioId: string, state: Record<string, unknown>): void {
    this.states.set(campaignId, {
      scenario_id: scenarioId,
      state: structuredClone(state),
      updated_at_utc: utcNowIso(),
    });
  }

  loadState(campaignId: string): { scenario_id: string; state: Record<string, unknown> } | null {
    const found = this.states.get(campaignId);
    if (!found) return null;
    return {
      scenario_id: found.scenario_id,
      state: structuredClone(found.state),
    };
  }

  close(): void {
    // No-op
  }
}
