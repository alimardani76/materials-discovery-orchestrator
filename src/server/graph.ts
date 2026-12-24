import { ScientificMemoryDB } from "./db.ts";
import { GeminiBudgetError, GeminiPauseError } from "./security.ts";
import { E_APPLIED_V, E_REV_OER_V } from "./providers/simulator.ts";
import {
  buildBlindExperimentRequest,
  buildExperimentPlan,
  deriveScientificQuestionState,
  enforceScientificStatusRules,
  evaluateAdmissibleClaimUpdate,
  inferEndpointRole,
  integrateEvidenceDeterministic,
  isControlFollowupNeeded,
  rankCandidateExperiments,
  toBlindCommand,
} from "./engine.ts";
import { type LLMClient, extractDocumentCached } from "./llm.ts";
import { type EvidenceProvider, ManualEvidencePendingError } from "./providers/base.ts";
import {
  type CachedDocumentExtract,
  type CandidateProtocol,
  type EvidenceRecord,
  type ExperimentPlan,
  type HypothesisRecord,
  type LLMCriticResponse,
  LLMCriticJsonSchema,
  type LLMHypothesisGenerationResponse,
  LLMHypothesisGenerationJsonSchema,
  type LLMHypothesisRevisionItem,
  type LLMPredictionMatrixResponse,
  LLMPredictionMatrixJsonSchema,
  type LLMRefinementResponse,
  LLMRefinementJsonSchema,
  type PredictionOutcome,
  type TestbedSpec,
  createFrozenPrediction,
  createHypothesisRecord,
  newId,
  utcNowIso,
  validateJsonSchema,
} from "./schemas.ts";

export const HYPOTHESIS_GEN_PROMPT =
  "You are a mechanistic research scientist. Propose 4 to 6 distinct, falsifiable, " +
  "competing explanations for the scientific question using ONLY the grounded facts provided. " +
  "Include at least one physical mechanism, at least one potential coexisting/combined explanation, " +
  "and at least one artefact or confounding explanation (e.g., contamination, misleading proxy, " +
  "drift, or morphology/state shift). Never invent DFT numbers, citations, or probabilities. " +
  "Limit each claim to 1–2 assumptions and 1–2 short falsifiers. Each falsifier must be inconsistent with the claim if observed under appropriate controls; do not list outcomes that support the claim. " +
  "Distinguish non-detection from absence. Group mechanisms that the available measurements cannot separate and identify capability gaps without claiming proof. Prioritize testable claims.";

export const CRITIC_PROMPT =
  "You are an adversarial experimental critic. Do NOT grade, validate, or agree with the leading " +
  "hypotheses. Your ONLY job is to expose blind spots: propose zero to two genuinely distinct missing confounders, " +
  "measurement artefacts, or alternative physical explanations that are NOT yet listed, " +
  "Identify missing controls and flag measurement limitations, including any listed falsifier that actually supports its claim. Prefer a concise capability gap over another paraphrase. A falsifier must contradict, not support, the proposed claim.";

export const REFINEMENT_PROMPT =
  "You are proposing mechanistic conjectures and open uncertainties after a new experimental result compared against " +
  "FROZEN pre-execution predictions. Preserve intellectual honesty:\n" +
  "- Never ignore discrepancies or assign final claim statuses (authoritative statuses are determined deterministically from verified records).\n" +
  "- Keep the scientific statement, assumptions and falsifiers fixed for an existing ID; use new_hypotheses for a changed claim so prior evidence cannot transfer.\n" +
  "- Keep coexisting mechanisms open if both remain compatible.\n" +
  "- Only if a forecast miss or unexpected valid observation warrants a distinct causal claim, PROPOSE a new " +
  "hypothesis (kind='unexpected_alternative' or 'confounder' or 'artefact').\n" +
  "- Do NOT claim definitive mechanistic proof or falsification; consistency is conditional only.\n" +
  "- Never fabricate probabilities or numerical constants. Do not repeat the existing statement or change its falsifiers; provide a brief conjecture note and cite the relevant frozen comparison. New claims must not paraphrase existing ones.";

export const PREDICTION_MATRIX_PROMPT =
  "For EVERY listed hypothesis and EVERY listed candidate protocol, predict the expected " +
  "directional outcome relative to the baseline reference strictly BEFORE execution.\n" +
  "Allowed values for expected_outcome:\n" +
  "- 'higher': clearly above baseline beyond decision_delta\n" +
  "- 'lower': clearly below baseline beyond decision_delta\n" +
  "- 'unchanged': within +/-decision_delta of baseline\n" +
  "- 'mixed_or_drift': depends on prior run/cell history, uncontrolled factor, or near threshold\n" +
  "- 'unobservable': protocol cannot distinguish/detect this hypothesis's effect\n" +
  "- 'unknown': insufficient basis to commit\n" +
  "Be scientifically sharp: predictions must differ across protocols only where mechanisms truly differ. Each rationale <= 20 words. Do not invent a difference where the measurement cannot discriminate.";

export interface DiscoveryInterrupt {
  type: "experiment_approval" | "manual_evidence_required";
  campaign_id: string;
  cycle_number: number;
  request: Record<string, unknown>;
  frozen_predictions?: Array<Record<string, unknown>>;
  scores?: Array<Record<string, unknown>>;
  experiment_plan?: ExperimentPlan | null;
}

export interface DiscoveryState {
  campaign_id: string;
  cycle_number: number;
  last_evidence_id: string | null;
  last_request_id: string | null;
  pending_request_id: string | null;
  pending_protocol_id: string | null;
  pending_override_params: Record<string, unknown> | null;
  pending_prediction_version: number;
  approval_action: string;
  latest_scores: Array<Record<string, unknown>>;
  latest_equivalence_groups: Array<Record<string, unknown>>;
  prediction_matrix: Record<string, Record<string, string>>;
  rejected_protocol_ids: string[];
  done: boolean;
  stop_reason: string;
  llm_calls_this_cycle: number;
  pending_interrupt: DiscoveryInterrupt | null;
  awaiting_node: "human_approval" | "manual_evidence" | null;
  phase: "preflight" | "documents" | "ground" | "generate" | "critic" | "predict" | "approval" | "execute" | "repredict" | "done";
  pause: { message: string; retry_at: number; auto_retry: boolean; stage: string } | null;
  focused_hypothesis_ids: string[];
  shortlisted_protocol_ids: string[];
  experiment_plan?: ExperimentPlan | null;
}

function compactProtocolSummary(testbed: TestbedSpec): string {
  return testbed.baseline_protocols
    .map(
      (p) =>
        `- ${p.protocol_id}: ${p.title} | observable=${p.observable_name} (${p.observable_unit}) ` +
        `| assumed_reference=${testbed.reference_values[p.observable_name] ?? "not specified"}, precision=${p.expected_precision}, delta=${p.decision_delta} ` +
        `| cost=${p.expected_cost}, time=${p.expected_duration_hr}h ` +
        `| params=${JSON.stringify(p.intervention_params)} | controls=${JSON.stringify(p.controls_required)}`
    )
    .join("\n");
}

function compactLiteratureSummary(extracts: CachedDocumentExtract[]): string {
  if (extracts.length === 0) {
    return "No external literature extracts linked to this campaign.";
  }
  const lines: string[] = [];
  for (const ext of extracts) {
    for (const c of ext.extracted_claims.slice(0, 6)) {
      const neg = c.is_negative_result ? " [NEGATIVE/FAILED]" : "";
      lines.push(
        `- (${ext.source_locator})${neg}: ${String(c.claim)} | cond=${String(c.conditions)} ` +
          `| locate=${String(c.source_quote_or_locator)} | obs=${String(c.observable_and_units)} | unc=${String(c.uncertainty)} ` +
          `| limit=${String(c.limitation)}`
      );
    }
  }
  return lines.length > 0 ? lines.join("\n") : "No claims extracted from linked documents.";
}

function compactEvidenceSummary(records: EvidenceRecord[]): string {
  if (records.length === 0) {
    return "No experimental observations collected yet.";
  }
  return records
    .map((e) => {
      const val = e.observable_value === null ? "MISSING" : `${e.observable_value} ${e.observable_unit}`;
      const base = e.baseline_value === null ? "n/a" : `${e.baseline_value}`;
      return (
        `- run#${e.run_order} req=${e.request_id} cell=${e.cell_id} ` +
        `origin=${e.origin_type} obs=${e.observable_name}: ${val} (baseline=${base}, unc=${String(e.uncertainty)}, ` +
        `LOD=${String(e.detection_limit)}, below_lod=${e.below_lod}, control_passed=${String(e.control_passed)}) ` +
        `| recipe=${JSON.stringify(e.precursor_recipe)} | flags=${JSON.stringify(e.quality_flags)} ` +
        `| limits=${e.limitations.slice(0, 2).join("; ")}`
      );
    })
    .join("\n");
}

function compactHypothesesSummary(hyps: HypothesisRecord[]): string {
  return hyps
    .map(
      (h) =>
        `- ${h.hypothesis_id} (v${h.version}, kind=${h.kind}, status=${h.status}, ` +
        `support=${h.support_count}, contra=${h.contradiction_count}, inconcl=${h.inconclusive_count}): ` +
        `${h.statement} | assumptions=${JSON.stringify(h.assumptions.slice(0, 2))}`
    )
    .join("\n");
}

const MAX_FOCUSED_HYPOTHESES = 6;
const MAX_CANDIDATE_PROTOCOLS = 5;
const claimKey = (s: string) => s.toLowerCase().normalize("NFKC").replace(/[^\p{L}\p{N}]+/gu," ").trim();

// Scope the current question, never discard untested hypotheses or claim they are falsified.
function focusHypotheses(hyps: HypothesisRecord[]): HypothesisRecord[] {
  const pool = hyps.filter(h=>h.status!=="falsified");
  const ordered = pool.slice().sort((a,b)=>
    (a.support_count+a.contradiction_count+a.inconclusive_count)-(b.support_count+b.contradiction_count+b.inconclusive_count) ||
    a.cycle_created-b.cycle_created || a.hypothesis_id.localeCompare(b.hypothesis_id));
  // Retain coverage of different types before filling by least tested.
  const focused: HypothesisRecord[] = [];
  for (const candidate of ordered)
    if (!focused.some(h=>h.kind===candidate.kind)) focused.push(candidate);
  for (const candidate of ordered)
    if (focused.length<MAX_FOCUSED_HYPOTHESES && !focused.some(h=>h.hypothesis_id===candidate.hypothesis_id)) focused.push(candidate);
  return focused.slice(0,MAX_FOCUSED_HYPOTHESES);
}

export function shortlistProtocols(
  protos: CandidateProtocol[],
  counts: Record<string, number>,
  needControl: boolean,
  plan?: ExperimentPlan | null
): CandidateProtocol[] {
  // Deterministic, capability- and contrast-aware prescreen. No simulated outcomes are consulted.
  const selected: CandidateProtocol[] = [];
  const remaining = protos.filter((p) => p.level !== 0);
  const byId = new Map(remaining.map((p) => [p.protocol_id, p]));
  const pick = (p: CandidateProtocol | undefined) => {
    if (p && !selected.includes(p) && selected.length < MAX_CANDIDATE_PROTOCOLS) {
      selected.push(p);
    }
  };
  const ranked = remaining.slice().sort(
    (a, b) =>
      (counts[a.protocol_id] ?? 0) - (counts[b.protocol_id] ?? 0) ||
      (a.is_proxy_only ? 1 : 0) - (b.is_proxy_only ? 1 : 0) ||
      a.expected_cost + a.expected_duration_hr * 0.2 - (b.expected_cost + b.expected_duration_hr * 0.2) ||
      a.protocol_id.localeCompare(b.protocol_id)
  );

  if (needControl) {
    for (const p of ranked.filter((p) => p.is_reference_or_blank).slice(0, 2)) pick(p);
  }

  // Prioritize direct, unexecuted protocols aligned with the contrast plan first.
  if (plan && plan.capable && plan.prioritized_next_protocol_ids.length > 0) {
    for (const pid of plan.prioritized_next_protocol_ids) {
      if ((counts[pid] ?? 0) === 0) {
        pick(byId.get(pid));
      }
    }
  }

  if (!needControl && !selected.some((s) => s.is_reference_or_blank)) {
    pick(ranked.find((p) => p.is_reference_or_blank && !(counts[p.protocol_id] ?? 0)));
  }

  // Keep a direct, non-proxy test among shortlisted candidates if not already selected.
  if (!selected.some((s) => !s.is_control && !s.is_proxy_only && s.level === 2)) {
    pick(ranked.find((p) => !p.is_control && !p.is_proxy_only && p.level === 2));
  }

  const priorityRank = new Map<string, number>();
  plan?.prioritized_next_protocol_ids.forEach((pid, idx) => priorityRank.set(pid, idx));

  while (selected.length < MAX_CANDIDATE_PROTOCOLS) {
    const available = ranked.filter((p) => !selected.includes(p));
    if (!available.length) break;
    available.sort((a, b) => {
      const score = (p: CandidateProtocol) => {
        const prio = priorityRank.get(p.protocol_id);
        const prioBonus = prio !== undefined && (counts[p.protocol_id] ?? 0) === 0 ? -4 + prio * 0.2 : 0;
        return (
          (counts[p.protocol_id] ?? 0) * 10 +
          (p.is_proxy_only ? 5.0 : 0) +
          (p.is_control ? 0.5 : 0) +
          prioBonus +
          0.1 * (p.expected_cost + p.expected_duration_hr)
        );
      };
      return score(a) - score(b) || a.protocol_id.localeCompare(b.protocol_id);
    });
    pick(available[0]);
  }
  return selected;
}

export class DiscoveryOrchestrator {
  private readonly db: ScientificMemoryDB;
  private readonly llm: LLMClient;
  private readonly testbed: TestbedSpec;
  private readonly provider: EvidenceProvider;
  private readonly autoApprove: boolean;
  private readonly protocolMap: Map<string, CandidateProtocol>;
  private state: DiscoveryState;
  private readonly documents: Array<[string,string]>;

  constructor(options: {
    db: ScientificMemoryDB;
    llm: LLMClient;
    testbed: TestbedSpec;
    provider: EvidenceProvider;
    campaignId: string;
    autoApprove?: boolean;
    documents?: Array<[string,string]>;
  }) {
    this.db = options.db;
    this.llm = options.llm;
    this.testbed = options.testbed;
    this.provider = options.provider;
    this.autoApprove = options.autoApprove ?? false;
    this.documents = options.documents ?? [];
    this.protocolMap = new Map(this.testbed.baseline_protocols.map((p) => [p.protocol_id, p]));
    this.state = {
      campaign_id: options.campaignId,
      cycle_number: 0,
      last_evidence_id: null,
      last_request_id: null,
      pending_request_id: null,
      pending_protocol_id: null,
      pending_override_params: null,
      pending_prediction_version: 1,
      approval_action: "",
      latest_scores: [],
      latest_equivalence_groups: [],
      prediction_matrix: {},
      rejected_protocol_ids: [],
      done: false,
      stop_reason: "",
      llm_calls_this_cycle: 0,
      pending_interrupt: null,
      awaiting_node: null,
      phase: "preflight",
      pause: null,
      focused_hypothesis_ids: [],
      shortlisted_protocol_ids: [],
      experiment_plan: null,
    };
    this.rehydrateFromDb();
  }

  private rehydrateFromDb(): void {
    const cid = this.state.campaign_id;
    const cfg = this.db.getCampaign(cid);
    if (!cfg) return;
    const reqs = this.db.listExperimentRequests(cid);
    const evList = this.db.listEvidence(cid);
    const hyps = this.db.getLatestHypotheses(cid);
    if (reqs.length === 0 && evList.length === 0 && hyps.length === 0) return;

    const evReqIds = new Set(evList.map((e) => e.request_id));
    const lastEv = evList.at(-1);
    const maxCycle = Math.max(1, ...reqs.map((r) => r.cycle_number), evList.length);
    this.state.cycle_number = maxCycle;
    this.state.last_evidence_id = lastEv?.evidence_id ?? null;
    this.state.last_request_id = lastEv?.request_id ?? null;
    this.state.rejected_protocol_ids = reqs
      .filter((r) => r.cycle_number === maxCycle && r.approval_status === "rejected")
      .map((r) => r.protocol_id);
    this.state.focused_hypothesis_ids = focusHypotheses(hyps).map((h) => h.hypothesis_id);
    this.state.llm_calls_this_cycle = this.db.countLlmCalls(cid, maxCycle);

    if (cfg.status !== "active") {
      this.state.done = true;
      this.state.stop_reason = cfg.resolution_summary;
      this.state.phase = "done";
      return;
    }

    const pendingReq = [...reqs].reverse().find((r) => r.approval_status === "pending");
    if (pendingReq) {
      this.state.pending_request_id = pendingReq.request_id;
      this.state.pending_protocol_id = pendingReq.protocol_id;
      this.state.pending_prediction_version = pendingReq.prediction_version;
      this.state.awaiting_node = "human_approval";
      this.state.phase = "approval";
      const frozen = this.db.getFrozenPredictionsForRequest(cid, pendingReq.request_id, pendingReq.prediction_version);
      this.state.pending_interrupt = {
        type: "experiment_approval",
        campaign_id: cid,
        cycle_number: pendingReq.cycle_number,
        request: { ...pendingReq },
        frozen_predictions: frozen.map((f) => ({ ...f })),
      };
      return;
    }

    const awaitingManualReq = [...reqs]
      .reverse()
      .find((r) => r.approval_status === "approved" && !evReqIds.has(r.request_id));
    if (awaitingManualReq) {
      this.state.pending_request_id = awaitingManualReq.request_id;
      this.state.pending_protocol_id = awaitingManualReq.protocol_id;
      this.state.pending_prediction_version = awaitingManualReq.prediction_version;
      this.state.awaiting_node = "manual_evidence";
      this.state.phase = "execute";
      this.state.pending_interrupt = {
        type: "manual_evidence_required",
        campaign_id: cid,
        cycle_number: awaitingManualReq.cycle_number,
        request: { ...awaitingManualReq },
      };
      return;
    }

    this.state.phase = "ground";
  }

  getState(): DiscoveryState {
    return structuredClone(this.state);
  }

  private logEvent(
    cycle: number,
    node: string,
    eventType: string,
    message: string,
    payload: Record<string, unknown> = {}
  ): void {
    this.db.logRuntimeEvent({
      campaign_id: this.state.campaign_id,
      cycle_number: cycle,
      node_name: node,
      event_type: eventType,
      message,
      payload,
      timestamp_utc: utcNowIso(),
    });
  }

  /**
   * Single authoritative source of claim and question decisions across normal,
   * skipped-refinement, edited-protocol, resumed, and final-cycle paths.
   */
  private syncCampaignDecisions(
    cycle: number,
    opts?: {
      revisionByHyp?: Map<string, LLMHypothesisRevisionItem>;
      comparedIds?: Set<string>;
      modelId?: string;
      promptHash?: string;
    }
  ): {
    changes: Array<Record<string, unknown>>;
    questionState: ReturnType<typeof deriveScientificQuestionState>;
  } {
    const cid = this.state.campaign_id;
    const cfg = this.db.getCampaign(cid);
    if (!cfg) throw new Error(`Campaign '${cid}' not found.`);

    const existingHyps = this.db.getLatestHypotheses(cid);
    const allIntegrations = this.db.listIntegrationResults(cid);
    const allEvidence = this.db.listEvidence(cid);
    const allRequests = this.db.listExperimentRequests(cid);
    const proxyEvIds = new Set(
      allEvidence.filter((e) => e.is_proxy_only || e.is_control).map((e) => e.evidence_id)
    );
    const changes: Array<Record<string, unknown>> = [];

    for (const h of existingHyps) {
      const update = evaluateAdmissibleClaimUpdate({
        hypothesisId: h.hypothesis_id,
        hypothesis: h,
        allIntegrations,
        proxyEvidenceIds: proxyEvIds,
      });
      const rev = opts?.revisionByHyp?.get(h.hypothesis_id);
      const isCompared = opts?.comparedIds ? opts.comparedIds.has(h.hypothesis_id) : false;
      const reasonChanged =
        JSON.stringify(h.reason_codes ?? []) !== JSON.stringify(update.reason_codes);
      const metricsChanged =
        update.status !== h.status ||
        update.relative_support_label !== h.relative_support_label ||
        update.support_count !== h.support_count ||
        update.contradiction_count !== h.contradiction_count ||
        update.inconclusive_count !== h.inconclusive_count ||
        reasonChanged ||
        h.rationale !== update.deterministic_summary;

      if (!metricsChanged && !(isCompared && rev)) {
        continue;
      }

      const conjectureNote = rev?.revision_rationale
        ? rev.revision_rationale
        : h.llm_conjecture_note ?? "";

      const updated = createHypothesisRecord({
        hypothesis_id: h.hypothesis_id,
        campaign_id: cid,
        version: h.version + 1,
        cycle_created: h.cycle_created,
        cycle_updated: cycle,
        statement: h.statement,
        kind: h.kind,
        assumptions: h.assumptions,
        falsifiers: h.falsifiers,
        coexists_with: h.coexists_with,
        status: update.status,
        relative_support_label: update.relative_support_label,
        support_count: update.support_count,
        contradiction_count: update.contradiction_count,
        inconclusive_count: update.inconclusive_count,
        rationale: update.deterministic_summary,
        parent_hypothesis_id: h.hypothesis_id,
        origin: "revised",
        exclusivity: h.exclusivity,
        trusted_implication_rule: h.trusted_implication_rule,
        reason_codes: update.reason_codes,
        llm_conjecture_note: conjectureNote,
        model_id: opts?.modelId ?? "deterministic",
        prompt_hash: opts?.promptHash ?? "",
      });

      this.db.appendHypothesis(updated);
      changes.push({
        hypothesis_id: h.hypothesis_id,
        old_status: h.status,
        new_status: update.status,
        llm_proposed_status_ignored: rev?.new_status ?? null,
        reason_codes: update.reason_codes,
        rationale: update.deterministic_summary,
        llm_conjecture_note: conjectureNote,
      });
    }

    const questionState = deriveScientificQuestionState({
      campaign: cfg,
      hypotheses: this.db.getLatestHypotheses(cid),
      evidence: allEvidence,
      requests: allRequests,
      integrations: allIntegrations,
    });
    return { changes, questionState };
  }

  private nodeGroundEvidence(): void {
    const cid = this.state.campaign_id;
    const cycle = this.state.cycle_number + 1;
    const cfg = this.db.getCampaign(cid);
    if (!cfg) {
      throw new Error(`Campaign '${cid}' not found.`);
    }
    const relEvidence = this.db.getRelevantEvidence(cid, 4, 3);
    this.logEvent(
      cycle,
      "ground_evidence",
      "retrieved",
      `Cycle ${cycle}: retrieved ${relEvidence.length} relevant observation(s).`,
      { evidence_ids: relEvidence.map((e) => e.evidence_id) }
    );
    this.state.cycle_number = cycle;
    this.state.llm_calls_this_cycle = 0;
    this.state.rejected_protocol_ids = [];
    this.state.focused_hypothesis_ids = [];
    this.state.shortlisted_protocol_ids = [];
  }

  private async nodeGenerateOrRevise(): Promise<void> {
    const cid = this.state.campaign_id;
    const cycle = this.state.cycle_number;
    const cfg = this.db.getCampaign(cid);
    if (!cfg) throw new Error(`Campaign '${cid}' not found.`);

    const existingHyps = this.db.getLatestHypotheses(cid);
    const relEvidence = this.db.getRelevantEvidence(cid, 4, 3);
    let callsUsed = this.state.llm_calls_this_cycle;
    const litSummary = compactLiteratureSummary(this.db.getCampaignDocumentExtracts(cid));

    if (existingHyps.length === 0) {
      const userPrompt =
        `Scientific question: ${cfg.scientific_question}\n` +
        `Testbed domain: ${this.testbed.name} — ${this.testbed.domain_summary}\n` +
        `Known limitations:\n- ${this.testbed.limitations_checklist.join("\n- ")}\n\n` +
        `Available protocols:\n${compactProtocolSummary(this.testbed)}\n\n` +
        `Grounded evidence:\n${compactEvidenceSummary(relEvidence)}\n\n` +
        `Grounded literature claims:\n${litSummary}`;

      this.logEvent(cycle, "hypothesis_generation", "step_started", `Generating competing hypotheses`);
      const [dto, meta] = await this.llm.generateStructured<LLMHypothesisGenerationResponse>({
        role: "hypothesis_generation",
        systemPrompt: HYPOTHESIS_GEN_PROMPT,
        userPrompt,
        schema: LLMHypothesisGenerationJsonSchema,
        campaignId: cid,
        cycleNumber: cycle,
      });
      validateJsonSchema(dto, LLMHypothesisGenerationJsonSchema);
      callsUsed += 1;

      const seenIds = new Set<string>(), seenClaims = new Set<string>();
      const hyps = (dto.hypotheses ?? []).filter(h=>{
        const key=claimKey(h.statement);
        if (!key || seenIds.has(h.hypothesis_id)||seenClaims.has(key)) return false;
        seenIds.add(h.hypothesis_id);seenClaims.add(key);return true;
      });
      for (const h of hyps) {
        this.db.appendHypothesis(
          createHypothesisRecord({
            hypothesis_id: h.hypothesis_id,
            campaign_id: cid,
            version: 1,
            cycle_created: cycle,
            cycle_updated: cycle,
            statement: h.statement,
            kind: h.kind,
            assumptions: h.assumptions ?? [],
            falsifiers: h.falsifiers ?? [],
            coexists_with: h.coexists_with ?? [],
            status: "active",
            relative_support_label: "plausible_untested",
            rationale: h.rationale,
            origin: "llm_generated",
            model_id: meta.model_id,
            prompt_hash: meta.prompt_hash,
          })
        );
      }

      this.logEvent(
        cycle,
        "generate_or_revise",
        "hypotheses_generated",
        `Dynamically generated ${hyps.length} competing hypotheses.`,
        { hypothesis_ids: hyps.map((h) => h.hypothesis_id) }
      );
      this.state.llm_calls_this_cycle = callsUsed;
      return;
    }

    const latestIntegrations = this.db.listIntegrationResults(cid, Math.max(1, cycle - 1));
    const decisive = latestIntegrations.some(
      (r) => r.verdict === "supported" || r.verdict === "contradicted"
    );
    if (!decisive) {
      this.syncCampaignDecisions(cycle);
      this.db.appendInterpretationEvent({
        event_id: newId("evt"),
        campaign_id: cid,
        cycle_number: cycle,
        triggering_evidence_id: this.state.last_evidence_id,
        summary: "No decisive comparison. Hypotheses unchanged; uncertainty retained without a model call.",
        hypothesis_changes: [],
        new_hypotheses_added: [],
        unresolved_uncertainties: [],
        abstention_recommended: false,
        abstention_reason: "",
        caveat: "Inconclusive or incompatible evidence cannot prove or disprove a mechanism.",
        timestamp_utc: utcNowIso(),
      });
      this.logEvent(
        cycle,
        "generate_or_revise",
        "refinement_skipped",
        "No decisive evidence: deterministic ledger update; no LLM refinement."
      );
      return;
    }
    const intLines =
      latestIntegrations.length > 0
        ? latestIntegrations.map(
            (r) =>
              `- ${r.hypothesis_id}: verdict=${r.verdict} (pred=${r.predicted_outcome}, obs=${r.observed_outcome}, delta=${String(r.observed_delta)}) — ${r.explanation}`
          )
        : ["No integration results from previous cycle."];

    const comparedIds = new Set(latestIntegrations.map(r=>r.hypothesis_id));
    const userPrompt =
      `Scientific question: ${cfg.scientific_question}\n` +
      `Testbed: ${this.testbed.name}\n` +
      `Remaining budget: cost=${cfg.remaining_cost_budget.toFixed(2)}/${cfg.total_cost_budget.toFixed(2)}, ` +
      `time=${cfg.remaining_time_budget_hr.toFixed(1)}h/${cfg.total_time_budget_hr.toFixed(1)}h\n\n` +
      `Current hypotheses:\n${compactHypothesesSummary(existingHyps.filter(h=>h.status!=="falsified"&&comparedIds.has(h.hypothesis_id)))}\n\n` +
      `Other claims (not assessed; do not revise or duplicate): ${existingHyps.filter(h=>!comparedIds.has(h.hypothesis_id)).map(h=>h.hypothesis_id+": "+h.statement).join("; ")}\n\n` +
      `Latest pre-registered comparison results (deterministic Layer 3):\n${intLines.join("\n")}\n\n` +
      `Selective evidence history:\n${compactEvidenceSummary(relEvidence)}\n\n` +
      `Available observables/protocols:\n${compactProtocolSummary(this.testbed)}\n\n` +
      `Grounded literature claims:\n${litSummary}`;

    this.logEvent(cycle, "sequential_refinement", "step_started", `Revising hypotheses against the evidence`);
    const [dto, meta] = await this.llm.generateStructured<LLMRefinementResponse>({
      role: "sequential_refinement",
      systemPrompt: REFINEMENT_PROMPT,
      userPrompt,
      schema: LLMRefinementJsonSchema,
      campaignId: cid,
      cycleNumber: cycle,
    });
    validateJsonSchema(dto, LLMRefinementJsonSchema);
    callsUsed += 1;

    const byId = new Map(existingHyps.map((h) => [h.hypothesis_id, h]));
    const uniqueRevisions = new Map<string, LLMHypothesisRevisionItem>();
    for (const r of dto.revisions ?? []) {
      if (byId.has(r.hypothesis_id) && comparedIds.has(r.hypothesis_id)) {
        uniqueRevisions.set(r.hypothesis_id, r);
      }
    }

    const { changes, questionState } = this.syncCampaignDecisions(cycle, {
      revisionByHyp: uniqueRevisions,
      comparedIds,
      modelId: meta.model_id,
      promptHash: meta.prompt_hash,
    });

    const newIds: string[] = [];
    const hasContradiction = latestIntegrations.some(r=>r.verdict==="contradicted");
    const distinctClaims = new Set(existingHyps.map(h=>claimKey(h.statement)));
    for (const nh of hasContradiction ? dto.new_hypotheses ?? [] : []) {
      if(newIds.length>=1)break;
      const key = claimKey(nh.statement);
      if (!key || byId.has(nh.hypothesis_id) || newIds.includes(nh.hypothesis_id) || distinctClaims.has(key)) continue;
      distinctClaims.add(key);
      this.db.appendHypothesis(
        createHypothesisRecord({
          hypothesis_id: nh.hypothesis_id,
          campaign_id: cid,
          version: 1,
          cycle_created: cycle,
          cycle_updated: cycle,
          statement: nh.statement,
          kind: nh.kind,
          assumptions: nh.assumptions ?? [],
          falsifiers: nh.falsifiers ?? [],
          coexists_with: nh.coexists_with ?? [],
          status: "active",
          relative_support_label: "plausible_untested",
          rationale: "Untested LLM-proposed claim; awaiting pre-registered forecast and evidence.",
          llm_conjecture_note: nh.rationale,
          origin: "llm_generated",
          model_id: meta.model_id,
          prompt_hash: meta.prompt_hash,
        })
      );
      newIds.push(nh.hypothesis_id);
    }

    this.db.appendInterpretationEvent({
      event_id: newId("evt"),
      campaign_id: cid,
      cycle_number: cycle,
      triggering_evidence_id: this.state.last_evidence_id,
      summary: dto.interpretation_summary,
      hypothesis_changes: changes,
      new_hypotheses_added: newIds,
      unresolved_uncertainties: dto.unresolved_uncertainties ?? [],
      abstention_recommended: Boolean(dto.recommend_abstention),
      abstention_reason: dto.abstention_reason ?? "",
      caveat:
        "Model interpretation notes are conjectures only; authoritative statuses and conclusions are computed deterministically from accepted records.",
      timestamp_utc: utcNowIso(),
    });

    this.logEvent(cycle, "generate_or_revise", "hypotheses_revised", questionState.bounded_conclusion, {
      changes: changes.length,
      new_hypotheses: newIds,
      abstain: dto.recommend_abstention,
    });

    this.state.llm_calls_this_cycle = callsUsed;
    if (dto.recommend_abstention && cycle >= 2) {
      cfg.status = "unresolved_stopped";
      cfg.resolution_summary = `Abstained as unresolved. ${questionState.bounded_conclusion}`;
      this.db.updateCampaign(cfg);
      this.state.done = true;
      this.state.stop_reason = cfg.resolution_summary;
    }
  }

  private async nodeAdversarialCritic(): Promise<void> {
    const cid = this.state.campaign_id;
    const cycle = this.state.cycle_number;
    const cfg = this.db.getCampaign(cid);
    if (!cfg) throw new Error(`Campaign '${cid}' not found.`);

    let callsUsed = this.state.llm_calls_this_cycle;
    if (callsUsed >= cfg.max_llm_calls_per_cycle - 1) {
      return;
    }

    const hyps = this.db.getLatestHypotheses(cid);
    const active = hyps.filter((h) => h.status !== "falsified");
    const relEvidence = this.db.getRelevantEvidence(cid, 3, 3);
    const latestInts = this.db.listIntegrationResults(cid, Math.max(1, cycle - 1));
    const hasSurprise = latestInts.some((r) => r.verdict === "contradicted");

    if (cycle > 1 && (!hasSurprise || this.db.listInterpretationEvents(cid).at(-1)?.new_hypotheses_added.length)) {
      this.logEvent(
        cycle,
        "adversarial_critic",
        "skipped_budget",
        "Skipped critic call this cycle (no contradiction/anomaly); preserving call budget."
      );
      return;
    }

    const litSummary = compactLiteratureSummary(this.db.getCampaignDocumentExtracts(cid));
    const userPrompt =
      `Scientific question: ${cfg.scientific_question}\n` +
      `Current non-falsified hypotheses:\n${compactHypothesesSummary(active)}\n\n` +
      `Known testbed limitations:\n- ${this.testbed.limitations_checklist.join("\n- ")}\n\n` +
      `Evidence so far:\n${compactEvidenceSummary(relEvidence)}\n\n` +
      `Candidate protocols:\n${compactProtocolSummary(this.testbed)}\n\n` +
      `Grounded literature claims:\n${litSummary}`;

    this.logEvent(cycle, "adversarial_critic", "step_started", `Checking alternative explanations and controls`);
    const [dto, meta] = await this.llm.generateStructured<LLMCriticResponse>({
      role: "adversarial_critic",
      systemPrompt: CRITIC_PROMPT,
      userPrompt,
      schema: LLMCriticJsonSchema,
      campaignId: cid,
      cycleNumber: cycle,
    });
    validateJsonSchema(dto, LLMCriticJsonSchema);
    callsUsed += 1;

    const existingIds = new Set(hyps.map((h) => h.hypothesis_id));
    const existingClaims = new Set(hyps.map(h=>claimKey(h.statement)));
    const added: string[] = [];
    for (const ch of dto.additional_hypotheses ?? []) {
      if(added.length>=2)break;
      const hid = ch.hypothesis_id, key=claimKey(ch.statement);
      if (!key || existingIds.has(hid)||existingClaims.has(key)) continue;
      existingClaims.add(key);
      existingIds.add(hid);
      this.db.appendHypothesis(
        createHypothesisRecord({
          hypothesis_id: hid,
          campaign_id: cid,
          version: 1,
          cycle_created: cycle,
          cycle_updated: cycle,
          statement: ch.statement,
          kind: ch.kind,
          assumptions: ch.assumptions ?? [],
          falsifiers: ch.falsifiers ?? [],
          coexists_with: ch.coexists_with ?? [],
          status: "active",
          relative_support_label: "plausible_untested",
          rationale: `[Critic] ${ch.rationale}`,
          origin: "critic_generated",
          model_id: meta.model_id,
          prompt_hash: meta.prompt_hash,
        })
      );
      added.push(hid);
    }

    this.logEvent(
      cycle,
      "adversarial_critic",
      "critique_completed",
      `Critic added ${added.length} hypothesis/confounder(s); flagged ${(dto.potential_confounders ?? []).length} risk(s).`,
      {
        added,
        confounders: dto.potential_confounders ?? [],
        missing_controls: dto.missing_controls ?? [],
        protocol_gap: dto.suggested_protocol_gap ?? "",
      }
    );
    this.state.llm_calls_this_cycle = callsUsed;
  }

  private async nodePredictAndSelect(): Promise<void> {
    const cid = this.state.campaign_id;
    const cycle = this.state.cycle_number;
    const cfg = this.db.getCampaign(cid);
    if (!cfg) throw new Error(`Campaign '${cid}' not found.`);

    if (cycle > cfg.max_cycles) {
      const { questionState } = this.syncCampaignDecisions(cycle);
      cfg.status = "budget_exhausted";
      cfg.resolution_summary = `Reached max_cycles (${cfg.max_cycles}). ${questionState.bounded_conclusion}`;
      this.db.updateCampaign(cfg);
      this.state.done = true;
      this.state.stop_reason = cfg.resolution_summary;
      return;
    }

    const hyps = this.db.getLatestHypotheses(cid);
    const allActive = hyps.filter(h=>h.status!=="falsified");
    const active = this.state.focused_hypothesis_ids.length ? allActive.filter(h=>this.state.focused_hypothesis_ids.includes(h.hypothesis_id)) : focusHypotheses(hyps);
    this.state.focused_hypothesis_ids = active.map(h=>h.hypothesis_id);
    if (active.length === 0) {
      const { questionState } = this.syncCampaignDecisions(cycle);
      cfg.status = "unresolved_stopped";
      cfg.resolution_summary = `All active claims rejected in scope; new physical model required. ${questionState.bounded_conclusion}`;
      this.db.updateCampaign(cfg);
      this.state.done = true;
      this.state.stop_reason = cfg.resolution_summary;
      return;
    }

    const priorReqs = this.db.listExperimentRequests(cid);
    const executedCounts: Record<string, number> = {};
    for (const req of priorReqs) {
      if (req.approval_status === "executed") {
        executedCounts[req.protocol_id] = (executedCounts[req.protocol_id] ?? 0) + 1;
      }
    }

    const evHistory = this.db.listEvidence(cid);
    const plan = buildExperimentPlan({
      scientificQuestion: cfg.scientific_question,
      testbed: this.testbed,
      evidenceHistory: evHistory,
      requests: priorReqs,
      executedProtocolCounts: executedCounts,
      remainingCost: cfg.remaining_cost_budget,
      remainingTimeHr: cfg.remaining_time_budget_hr,
      remainingCycles: Math.max(0, cfg.max_cycles - cycle + 1),
      maxCycles: cfg.max_cycles,
      costBudgetTotal: cfg.total_cost_budget,
      timeBudgetTotal: cfg.total_time_budget_hr,
    });
    this.state.experiment_plan = plan;

    if (!plan.capable) {
      const { questionState } = this.syncCampaignDecisions(cycle);
      cfg.status = "unresolved_stopped";
      cfg.resolution_summary = `${plan.untestable_reason} ${questionState.bounded_conclusion}`.trim();
      this.db.updateCampaign(cfg);
      this.logEvent(cycle, "experiment_design", "capability_gap_detected", plan.untestable_reason, {
        missing_capabilities: plan.missing_capabilities,
      });
      this.state.shortlisted_protocol_ids = [];
      this.state.done = true;
      this.state.stop_reason = cfg.resolution_summary;
      return;
    }

    const rejected = new Set(this.state.rejected_protocol_ids);
    const eligible = this.testbed.baseline_protocols.filter(
      (p) =>
        p.level !== 0 &&
        p.expected_cost <= cfg.remaining_cost_budget &&
        p.expected_duration_hr <= cfg.remaining_time_budget_hr &&
        !rejected.has(p.protocol_id)
    );
    if (eligible.length === 0) {
      const { questionState } = this.syncCampaignDecisions(cycle);
      cfg.status = "budget_exhausted";
      cfg.resolution_summary = `No feasible protocol within remaining budget (cost=${cfg.remaining_cost_budget.toFixed(2)}, time=${cfg.remaining_time_budget_hr.toFixed(1)}h). ${questionState.bounded_conclusion}`;
      this.db.updateCampaign(cfg);
      this.state.done = true;
      this.state.stop_reason = cfg.resolution_summary;
      return;
    }

    let callsUsed = this.state.llm_calls_this_cycle;
    if (callsUsed >= cfg.max_llm_calls_per_cycle) {
      const { questionState } = this.syncCampaignDecisions(cycle);
      cfg.status = "unresolved_stopped";
      cfg.resolution_summary = `Automatic LLM call budget exhausted; no further experiment selected. ${questionState.bounded_conclusion}`;
      this.db.updateCampaign(cfg);
      this.state.done = true;
      this.state.stop_reason = cfg.resolution_summary;
      return;
    }

    const [controlNeeded] = isControlFollowupNeeded(evHistory);
    const feasibleProtos = shortlistProtocols(eligible, executedCounts, controlNeeded, plan);
    this.state.shortlisted_protocol_ids = feasibleProtos.map((p) => p.protocol_id);
    this.logEvent(
      cycle,
      "prescreen",
      "shortlist_created",
      `Evaluating ${active.length}/${allActive.length} non-falsified hypotheses and ${feasibleProtos.length}/${eligible.length} eligible protocols; other possibilities remain untested.`,
      {
        focused_hypothesis_ids: this.state.focused_hypothesis_ids,
        shortlisted_protocol_ids: this.state.shortlisted_protocol_ids,
        goal_mode: plan.goal_mode,
      }
    );
    const userPrompt =
      `Active (non-falsified) hypotheses:\n${compactHypothesesSummary(active)}\n\n` +
      `Candidate protocols:\n` +
      feasibleProtos
        .map(
          (p) =>
            `- ${p.protocol_id}: ${p.title} | observable=${p.observable_name} ` +
            `| delta=${p.decision_delta} | assumed_reference=${
              cfg.provider_type === "simulator"
                ? (this.testbed.reference_values[p.observable_name] ?? "not specified")
                : "empirical reference required"
            } | params=${JSON.stringify(p.intervention_params)}`
        )
        .join("\n");

    this.logEvent(cycle, "prediction_matrix", "step_started", `Predicting outcomes for ${feasibleProtos.length} experiments`);
    const [dto, meta] = await this.llm.generateStructured<LLMPredictionMatrixResponse>({
      role: "prediction_matrix",
      systemPrompt: PREDICTION_MATRIX_PROMPT,
      userPrompt,
      schema: LLMPredictionMatrixJsonSchema,
      campaignId: cid,
      cycleNumber: cycle,
    });
    validateJsonSchema(dto, LLMPredictionMatrixJsonSchema);
    callsUsed += 1;

    const matrix: Record<string, Record<string, PredictionOutcome>> = {};
    for (const h of active) matrix[h.hypothesis_id] = {};
    const reasoningMap = new Map<string, string>();
    const feasibleIds = new Set(feasibleProtos.map((p) => p.protocol_id));
    const seenCells = new Set<string>();

    for (const cell of dto.predictions ?? []) {
      if (cell.hypothesis_id in matrix && feasibleIds.has(cell.protocol_id)) {
        const key = `${cell.hypothesis_id}::${cell.protocol_id}`;
        if (seenCells.has(key)) {
          matrix[cell.hypothesis_id][cell.protocol_id] = "unknown";
          reasoningMap.set(key, "Duplicate LLM prediction; treated as unknown.");
          continue;
        }
        seenCells.add(key);
        matrix[cell.hypothesis_id][cell.protocol_id] = cell.expected_outcome;
        reasoningMap.set(key, cell.reasoning);
      }
    }

    this.logEvent(cycle, "ranking", "step_started", "Ranking experiments by discrimination, cost and time");
    const [scores, eqGroups] = rankCandidateExperiments({
      testbed: { ...this.testbed, baseline_protocols: feasibleProtos },
      activeHypotheses: active,
      predictionMatrix: matrix,
      remainingCost: cfg.remaining_cost_budget,
      remainingTimeHr: cfg.remaining_time_budget_hr,
      remainingCycles: Math.max(0, cfg.max_cycles - cycle + 1),
      executedProtocolCounts: executedCounts,
      evidenceHistory: evHistory,
      scientificQuestion: cfg.scientific_question,
      plan,
    });

    const chosenScore = scores.find((s) => s.feasible && s.composite_score > 0 && !rejected.has(s.protocol_id));
    if (!chosenScore) {
      const { questionState } = this.syncCampaignDecisions(cycle);
      cfg.status = "unresolved_stopped";
      cfg.resolution_summary = `No informative or required-control protocol selected within the evaluated shortlist; unevaluated alternatives remain unresolved. ${questionState.bounded_conclusion}`;
      this.db.updateCampaign(cfg);
      this.state.done = true;
      this.state.stop_reason = cfg.resolution_summary;
      return;
    }

    const maxEqSplit = Math.max(...scores.filter((s) => s.feasible).map((s) => s.equivalence_groups_separated), 0);
    const { questionState } = this.syncCampaignDecisions(cycle);

    if (cycle > 2 && questionState.resolved && !chosenScore.forced_control_priority) {
      cfg.status = "resolved";
      cfg.resolution_summary = `Scoped resolution verified within tested contrast and controls. ${questionState.bounded_conclusion}`;
      this.db.updateCampaign(cfg);
      this.state.done = true;
      this.state.stop_reason = cfg.resolution_summary;
      this.state.llm_calls_this_cycle = callsUsed;
      return;
    }

    if (
      cycle > 2 &&
      active.length > 1 &&
      maxEqSplit === 0 &&
      !chosenScore.forced_control_priority &&
      active.length===allActive.length && eligible.length===feasibleProtos.length && feasibleProtos.every((p) => (executedCounts[p.protocol_id] ?? 0) >= 1)
    ) {
      cfg.status = "unresolved_stopped";
      cfg.resolution_summary = `Unresolved: competing hypotheses remain indistinguishable under all feasible protocols. ${questionState.bounded_conclusion}`;
      this.db.updateCampaign(cfg);
      this.state.done = true;
      this.state.stop_reason = cfg.resolution_summary;
      this.state.llm_calls_this_cycle = callsUsed;
      return;
    }

    const chosenProto = this.protocolMap.get(chosenScore.protocol_id);
    if (!chosenProto) throw new Error(`Unknown protocol_id: ${chosenScore.protocol_id}`);

    const runOrder = this.db.getNextRunOrder(cid);
    const req = buildBlindExperimentRequest({
      campaignId: cid,
      cycleNumber: cycle,
      protocol: chosenProto,
      runOrder,
      rankingJustification: chosenScore.justification,
      approvalStatus: this.autoApprove ? "approved" : "pending",
      predictionVersion: 1,
    });
    this.db.saveExperimentRequest(req);

    const frozenRows = active.map((h) =>
      createFrozenPrediction({
        campaign_id: cid,
        cycle_number: cycle,
        request_id: req.request_id,
        prediction_version: 1,
        protocol_id: chosenProto.protocol_id,
        hypothesis_id: h.hypothesis_id,
        hypothesis_version: h.version,
        observable_name: chosenProto.observable_name,
        observable_unit: chosenProto.observable_unit,
        baseline_reference_value:
          cfg.provider_type === "simulator"
            ? (this.testbed.reference_values[chosenProto.observable_name] ?? null)
            : null,
        expected_outcome: matrix[h.hypothesis_id]?.[chosenProto.protocol_id] ?? "unknown",
        decision_delta: chosenProto.decision_delta,
        reasoning:
          reasoningMap.get(`${h.hypothesis_id}::${chosenProto.protocol_id}`) ??
          "Prediction recorded prior to execution.",
        frozen_before_execution: true,
        exclusivity: h.exclusivity ?? "conditional",
        trusted_implication_rule: h.trusted_implication_rule ?? null,
        assumptions: [...h.assumptions],
        required_controls: [...chosenProto.controls_required],
        scope: h.trusted_implication_rule ? "scoped_claim" : "conditional_forecast",
        endpoint_role: inferEndpointRole(chosenProto.observable_name, chosenProto),
        material_state: { ...chosenProto.intervention_params },
        model_id: meta.model_id,
        prompt_hash: meta.prompt_hash,
      })
    );
    this.db.appendFrozenPredictions(frozenRows);

    this.logEvent(
      cycle,
      "predict_and_select",
      "experiment_proposed",
      `Proposed ${chosenProto.protocol_id} (${frozenRows.length} frozen predictions recorded).`,
      {
        request_id: req.request_id,
        protocol_id: chosenProto.protocol_id,
        score: chosenScore.composite_score,
        eq_groups: eqGroups.length,
      }
    );

    this.state.pending_request_id = req.request_id;
    this.state.pending_protocol_id = chosenProto.protocol_id;
    this.state.pending_prediction_version = 1;
    this.state.latest_scores = scores.map((s) => ({ ...s }));
    this.state.latest_equivalence_groups = eqGroups.map((g) => ({ ...g }));
    this.state.prediction_matrix = matrix;
    this.state.llm_calls_this_cycle = callsUsed;
    this.state.done = false;
  }

  private prepareHumanApprovalInterrupt(): DiscoveryInterrupt | null {
    const cid = this.state.campaign_id;
    const cycle = this.state.cycle_number;
    const reqId = this.state.pending_request_id;
    if (!reqId) {
      this.state.approval_action = "abort";
      this.state.done = true;
      this.state.stop_reason = "No pending request.";
      return null;
    }
    const req = this.db.getExperimentRequest(reqId);
    if (!req) {
      this.state.approval_action = "abort";
      this.state.done = true;
      this.state.stop_reason = "Pending request missing.";
      return null;
    }

    if (this.autoApprove) {
      req.approval_status = "approved";
      req.approval_note = "Auto-approved in benchmark/batch mode.";
      this.db.saveExperimentRequest(req);
      this.state.approval_action = "approve";
      return null;
    }

    const frozen = this.db.getFrozenPredictionsForRequest(cid, reqId, req.prediction_version);
    const intr: DiscoveryInterrupt = {
      type: "experiment_approval",
      campaign_id: cid,
      cycle_number: cycle,
      request: { ...req },
      frozen_predictions: frozen.map((f) => ({ ...f })),
      scores: this.state.latest_scores.slice(0, 5),
      experiment_plan: this.state.experiment_plan ?? null,
    };
    this.state.pending_interrupt = intr;
    this.state.awaiting_node = "human_approval";
    return intr;
  }

  private async handleApprovalDecision(decision: Record<string, unknown>): Promise<"execute" | "repredict" | "reject" | "abort"> {
    const cid = this.state.campaign_id;
    const cycle = this.state.cycle_number;
    const reqId = this.state.pending_request_id;
    const req = reqId ? this.db.getExperimentRequest(reqId) : null;
    if (!req) {
      this.state.done = true;
      this.state.stop_reason = "Pending request missing.";
      return "abort";
    }

    const action = String(decision.action ?? "approve").toLowerCase();
    const note = String(decision.note ?? "");
    this.state.pending_interrupt = null;
    this.state.awaiting_node = null;

    if (action === "approve") {
      req.approval_status = "approved";
      req.approval_note = note || "Approved by researcher.";
      this.db.saveExperimentRequest(req);
      this.logEvent(cycle, "human_approval", "approved", `Approved ${req.request_id}.`);
      this.state.approval_action = "approve";
      return "execute";
    }

    if (action === "modify") {
      const newProtoId = String(decision.protocol_id || req.protocol_id);
      const overrideParams = (decision.override_params as Record<string, unknown>) ?? {};
      const cfg = this.db.getCampaign(cid);
      const replacement = this.protocolMap.get(newProtoId);
      let valid = Boolean(
        cfg &&
          replacement && replacement.level !== 0 &&
          replacement.expected_cost <= cfg.remaining_cost_budget &&
          replacement.expected_duration_hr <= cfg.remaining_time_budget_hr
      );
      if (valid && replacement) {
        for (const [key, value] of Object.entries(overrideParams)) {
          if (!(key in replacement.intervention_params) || !(key in this.testbed.parameter_bounds)) {
            valid = false;
            break;
          }
          const [low, high] = this.testbed.parameter_bounds[key];
          if (typeof value !== "number" || !Number.isFinite(value) || value < low || value > high) {
            valid = false;
            break;
          }
        }
      }
      if (!valid) {
        this.logEvent(
          cycle,
          "human_approval",
          "invalid_modification",
          "Modification outside protocol/budget/parameter bounds."
        );
        this.state.approval_action = "reject";
        this.state.rejected_protocol_ids = [...this.state.rejected_protocol_ids, req.protocol_id];
        return "reject";
      }

      req.approval_status = "modified";
      req.approval_note = note || "Modified by researcher; regenerating frozen predictions.";
      this.db.saveExperimentRequest(req);
      this.logEvent(
        cycle,
        "human_approval",
        "modified",
        `Modified ${req.request_id} -> ${newProtoId}; re-prediction required before execution.`
      );
      this.state.approval_action = "modify";
      this.state.pending_protocol_id = newProtoId;
      this.state.pending_override_params = overrideParams;
      this.state.pending_prediction_version = req.prediction_version + 1;
      return "repredict";
    }

    if (action === "reject") {
      req.approval_status = "rejected";
      req.approval_note = note || "Rejected by researcher.";
      this.db.saveExperimentRequest(req);
      this.state.rejected_protocol_ids = [...this.state.rejected_protocol_ids, req.protocol_id];
      this.logEvent(cycle, "human_approval", "rejected", `Rejected ${req.protocol_id}.`);
      this.state.approval_action = "reject";
      return "reject";
    }

    req.approval_status = "aborted";
    req.approval_note = note || "Campaign aborted by researcher.";
    this.db.saveExperimentRequest(req);
    const cfg = this.db.getCampaign(cid);
    if (cfg) {
      cfg.status = "unresolved_stopped";
      cfg.resolution_summary = `Aborted by researcher: ${req.approval_note}`;
      this.db.updateCampaign(cfg);
    }
    this.logEvent(cycle, "human_approval", "aborted", "Campaign aborted by researcher.");
    this.state.approval_action = "abort";
    this.state.done = true;
    this.state.stop_reason = req.approval_note;
    return "abort";
  }

  private async nodeRepredictModified(): Promise<void> {
    const cid = this.state.campaign_id;
    const cycle = this.state.cycle_number;
    const oldReqId = this.state.pending_request_id;
    const protoId = String(this.state.pending_protocol_id);
    const proto = this.protocolMap.get(protoId);
    if (!proto) throw new Error(`Unknown protocol_id: ${protoId}`);
    const cfg = this.db.getCampaign(cid);
    if (!cfg) throw new Error(`Campaign '${cid}' not found.`);

    const override = { ...(this.state.pending_override_params ?? {}) };
    const newPredV = this.state.pending_prediction_version || 2;
    const hyps = this.db.getLatestHypotheses(cid).filter((h) => h.status !== "falsified" && this.state.focused_hypothesis_ids.includes(h.hypothesis_id));

    const userPrompt =
      `Modified experiment request requires UPDATED frozen predictions before execution.\n` +
      `Protocol: ${proto.protocol_id} — ${proto.title}\n` +
      `Modified parameters: ${JSON.stringify({ ...proto.intervention_params, ...override })}\n` +
      `Observable: ${proto.observable_name} (${proto.observable_unit}), delta=${proto.decision_delta}\n\n` +
      `Active hypotheses:\n${compactHypothesesSummary(hyps)}`;

    this.logEvent(cycle, "reprediction_modified", "step_started", `Recalculating predictions for the modified experiment`);
    const [dto, meta] = await this.llm.generateStructured<LLMPredictionMatrixResponse>({
      role: "reprediction_modified",
      systemPrompt: PREDICTION_MATRIX_PROMPT,
      userPrompt,
      schema: LLMPredictionMatrixJsonSchema,
      campaignId: cid,
      cycleNumber: cycle,
    });
    validateJsonSchema(dto, LLMPredictionMatrixJsonSchema);

    const predMap = new Map<string, [PredictionOutcome, string]>();
    for (const c of dto.predictions ?? []) {
      if (c.protocol_id === protoId) {
        predMap.set(c.hypothesis_id, [c.expected_outcome, c.reasoning]);
      }
    }

    const newReq = buildBlindExperimentRequest({
      campaignId: cid,
      cycleNumber: cycle,
      protocol: proto,
      runOrder: this.db.getNextRunOrder(cid),
      rankingJustification: "Researcher-modified request with freshly frozen predictions.",
      approvalStatus: "pending",
      modifiesRequestId: oldReqId,
      predictionVersion: newPredV,
      overrideParams: override,
    });
    this.db.saveExperimentRequest(newReq);

    this.db.appendFrozenPredictions(
      hyps.map((h) => {
        const entry = predMap.get(h.hypothesis_id);
        return createFrozenPrediction({
          campaign_id: cid,
          cycle_number: cycle,
          request_id: newReq.request_id,
          prediction_version: newPredV,
          protocol_id: proto.protocol_id,
          hypothesis_id: h.hypothesis_id,
          hypothesis_version: h.version,
          observable_name: proto.observable_name,
          observable_unit: proto.observable_unit,
          baseline_reference_value:
            cfg.provider_type === "simulator"
              ? (this.testbed.reference_values[proto.observable_name] ?? null)
              : null,
          expected_outcome: entry ? entry[0] : "unknown",
          decision_delta: proto.decision_delta,
          reasoning: entry ? entry[1] : "Updated after modification.",
          frozen_before_execution: true,
          exclusivity: h.exclusivity ?? "conditional",
          trusted_implication_rule: h.trusted_implication_rule ?? null,
          assumptions: [...h.assumptions],
          required_controls: [...proto.controls_required],
          scope: h.trusted_implication_rule ? "scoped_claim" : "conditional_forecast",
          endpoint_role: inferEndpointRole(proto.observable_name, proto),
          material_state: { ...proto.intervention_params, ...override },
          model_id: meta.model_id,
          prompt_hash: meta.prompt_hash,
        });
      })
    );

    this.logEvent(
      cycle,
      "repredict_modified",
      "predictions_refrozen",
      `Re-froze predictions (v${newPredV}) for modified request ${newReq.request_id}.`
    );

    this.state.pending_request_id = newReq.request_id;
    this.state.pending_override_params = null;
    this.state.llm_calls_this_cycle += 1;
  }

  private nodeExecuteAndIntegrate(resumedManual = false): DiscoveryInterrupt | null {
    const cid = this.state.campaign_id;
    const cycle = this.state.cycle_number;
    const reqId = this.state.pending_request_id;
    if (!reqId) {
      this.state.done = true;
      this.state.stop_reason = "No approved request to execute.";
      return null;
    }

    const req = this.db.getExperimentRequest(reqId);
    if (!req) throw new Error(`Request ${reqId} missing.`);

    const blindCmd = toBlindCommand(req);
    let evidence = this.db.getEvidenceForRequest(cid, reqId);
    if (!evidence) {
      if (this.provider.hasDataFor && !this.provider.hasDataFor(blindCmd)) {
        if (resumedManual) {
          throw new ManualEvidencePendingError(
            `Resumed without uploaded evidence for request '${req.request_id}'.`
          );
        }
        const intr: DiscoveryInterrupt = {
          type: "manual_evidence_required",
          campaign_id: cid,
          cycle_number: cycle,
          request: { ...req },
        };
        this.state.pending_interrupt = intr;
        this.state.awaiting_node = "manual_evidence";
        return intr;
      }

      const claimed = this.db.claimExperimentExecution(cid, reqId);
      if (!claimed) {
        evidence = this.db.getEvidenceForRequest(cid, reqId);
        if (!evidence) {
          throw new Error(`Request '${reqId}' is already claimed but has no persisted evidence record.`);
        }
      } else {
        try {
          this.logEvent(cycle, "execution", "step_started", `Running ${req.protocol_id} with the evidence provider`);
          evidence = this.provider.execute(blindCmd);
          this.db.recordExecution(req, evidence);
        } catch (err) {
          this.db.releaseExecutionClaimOnError(cid, reqId);
          throw err;
        }
      }
    }

    this.state.pending_interrupt = null;
    this.state.awaiting_node = null;

    const frozenPreds = this.db.getFrozenPredictionsForRequest(cid, reqId, req.prediction_version);
    const latestHyps: Record<string, HypothesisRecord> = {};
    for (const h of this.db.getLatestHypotheses(cid)) {
      latestHyps[h.hypothesis_id] = h;
    }

    this.logEvent(cycle, "comparison", "step_started", "Comparing the observation with frozen predictions");
    const integrations = integrateEvidenceDeterministic({
      campaignId: cid,
      cycleNumber: cycle,
      evidence,
      frozenPredictions: frozenPreds,
      hypothesesById: latestHyps,
    });
    this.db.appendIntegrationResults(integrations);
    this.syncCampaignDecisions(cycle);

    const supCnt = integrations.filter((r) => r.verdict === "supported").length;
    const conCnt = integrations.filter((r) => r.verdict === "contradicted").length;
    const incCnt = integrations.filter((r) => r.verdict === "inconclusive").length;

    this.logEvent(
      cycle,
      "execute_and_integrate",
      "evidence_integrated",
      `Executed ${req.protocol_id} (${evidence.origin_type}); observable=${String(evidence.observable_value)} ${evidence.observable_unit}; verdicts={sup:${supCnt}, con:${conCnt}, inc:${incCnt}}.`,
      { evidence_id: evidence.evidence_id, request_id: reqId }
    );

    this.state.last_evidence_id = evidence.evidence_id;
    this.state.last_request_id = reqId;
    this.state.pending_request_id = null;
    this.state.done = false;
    this.state.stop_reason = "";
    return null;
  }

  private finishAborted(note: string): void {
    const { questionState } = this.syncCampaignDecisions(this.state.cycle_number);
    const cfg = this.db.getCampaign(this.state.campaign_id);
    const summary = `${note} ${questionState.bounded_conclusion}`.trim();
    if (cfg) {
      cfg.status = "unresolved_stopped";
      cfg.resolution_summary = summary;
      this.db.updateCampaign(cfg);
    }
    this.state.done = true;
    this.state.stop_reason = summary;
    this.state.phase = "done";
    this.state.pause = null;
    this.state.pending_interrupt = null;
    this.state.awaiting_node = null;
  }

  private async advance(): Promise<DiscoveryState> {
    while (!this.state.done) {
      try {
        switch(this.state.phase) {
          case "preflight": {
            const cfg=this.db.getCampaign(this.state.campaign_id)!;
            // Analytical feasibility check of the declared simulator settings; no
            // provider measurement, no budget debit, no mechanism evidence.
            if (cfg.provider_type==="simulator" && this.testbed.baseline_protocols.some(p=>p.level===0&&p.observable_name==="overpotential_margin_V")) {
              const margin=Math.round((E_APPLIED_V-E_REV_OER_V)*10000)/10000;
              this.logEvent(0,"preflight","feasibility_checked",`Configured potential margin: ${margin} V (analytical only; no hypothesis test).`);
              if (!(margin>0)) {this.finishAborted("Configured potential is thermodynamically infeasible.");break;}
            }
            this.state.phase="documents";break;
          }
          case "documents":
            if(this.documents.length) {
              this.logEvent(0,"literature","step_started","Extracting evidence from uploaded literature");
              await runDocumentGrounding({llm:this.llm,db:this.db,campaignId:this.state.campaign_id,documents:this.documents});
            }
            this.state.phase="ground";break;
          case "ground": this.nodeGroundEvidence();this.state.phase="generate";break;
          case "generate": await this.nodeGenerateOrRevise();this.state.phase="critic";break;
          case "critic":
            if(this.state.cycle_number <= this.db.getCampaign(this.state.campaign_id)!.max_cycles) await this.nodeAdversarialCritic();
            this.state.phase="predict";break;
          case "predict": await this.nodePredictAndSelect();this.state.phase="approval";break;
          case "repredict": await this.nodeRepredictModified();this.state.phase="approval";break;
          case "approval": {
            const intr=this.prepareHumanApprovalInterrupt();
            if(intr)return this.getState();
            this.state.phase="execute";break;
          }
          case "execute": {
            const intr=this.nodeExecuteAndIntegrate(this.state.awaiting_node==="manual_evidence");
            if(intr)return this.getState();
            this.state.phase="ground";break;
          }
          case "done": return this.getState();
        }
      } catch(err) {
        if (err instanceof GeminiBudgetError && !this.autoApprove) {
          this.finishAborted(err.message);
          const cfg=this.db.getCampaign(this.state.campaign_id)!;
          cfg.status="budget_exhausted";this.db.updateCampaign(cfg);
          return this.getState();
        }
        if (!(err instanceof GeminiPauseError)) throw err;
        // Batch benchmarking cannot treat a paused campaign as a completed result.
        if(this.autoApprove) throw err;
        this.state.pause={message:err.message,retry_at:err.retryAt,auto_retry:err.autoRetry,stage:this.state.phase};
        this.logEvent(this.state.cycle_number,this.state.phase,"llm_paused",err.message,{retry_at:err.retryAt});
        return this.getState();
      }
    }
    this.state.phase="done";
    return this.getState();
  }

  async invokeStart(): Promise<DiscoveryState> {
    if(this.state.pause || this.state.awaiting_node || this.state.done) return this.getState();
    return this.advance();
  }

  async invokeResume(payload: Record<string, unknown>): Promise<DiscoveryState> {
    if (this.state.pause) {
      if(payload.action==="abort") {
        this.finishAborted("Aborted by researcher while waiting for Gemini.");
        return this.getState();
      }
      if(payload.action!=="continue" || Date.now()<this.state.pause.retry_at) return this.getState();
      this.state.pause=null;
      return this.advance();
    }
    if(this.state.awaiting_node==="manual_evidence") {
      return this.advance();
    }
    if(this.state.awaiting_node==="human_approval") {
      const outcome=await this.handleApprovalDecision(payload);
      if(outcome==="abort") {this.state.phase="done";return this.getState();}
      this.state.phase=outcome==="repredict"?"repredict":outcome==="reject"?"predict":"execute";
      return this.advance();
    }
    // Recover a checkpoint after an interrupted HTTP response without replaying a stage.
    return this.state.done ? this.getState() : this.advance();
  }

}

export async function runDocumentGrounding(input: {
  llm: LLMClient;
  db: ScientificMemoryDB;
  campaignId: string;
  documents: Array<[string, string]>;
}): Promise<CachedDocumentExtract[]> {
  const extracts: CachedDocumentExtract[] = [];
  for (const [locator, content] of input.documents) {
    const ext = await extractDocumentCached({
      llm: input.llm,
      db: input.db,
      sourceLocator: locator,
      text: content,
      campaignId: input.campaignId,
    });
    input.db.linkDocumentToCampaign(input.campaignId, ext);
    extracts.push(ext);
  }
  return extracts;
}
