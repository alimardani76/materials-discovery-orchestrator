import { Dashboard, type LiveFrame, readCampaign } from "./Dashboard";
import { useCallback, useEffect, useState } from "react";

interface CandidateProtocol {
  protocol_id: string;
  title: string;
  level?:number;
}

export interface TestbedSpec {
  testbed_id: string;
  name: string;
  baseline_protocols: CandidateProtocol[];
}

interface CampaignConfig {
  campaign_id: string;
  scientific_question: string;
  testbed_id: string;
  provider_type:
    | "simulator"
    | "historical_replay"
    | "manual_upload"
    | "external_api";
  scenario_id: string | null;
  model_id: string;
  total_cost_budget: number;
  total_time_budget_hr: number;
  remaining_cost_budget: number;
  remaining_time_budget_hr: number;
  max_cycles: number;
  status: string;
  resolution_summary: string;
}

interface HypothesisRecord {
  hypothesis_id: string;
  falsifiers: string[];
  version: number;
  cycle_updated: number;
  kind: string;
  status: string;
  relative_support_label: string;
  support_count: number;
  contradiction_count: number;
  inconclusive_count: number;
  origin: string;
  statement: string;
  rationale: string;
  reason_codes?: string[];
  llm_conjecture_note?: string;
}

interface EvidenceRecord {
  evidence_id: string;
  run_order: number;
  request_id: string;
  origin_type: string;
  cell_id: string;
  observable_name: string;
  observable_value: number | null;
  observable_unit: string;
  baseline_value: number | null;
  uncertainty: number | null;
  detection_limit: number | null;
  below_lod: boolean;
  control_passed: boolean | null;
  quality_flags: string[];
  source_locator: string;
}

interface FrozenPrediction {
  prediction_id: string;
  cycle_number: number;
  request_id: string;
  prediction_version: number;
  protocol_id: string;
  hypothesis_id: string;
  expected_outcome: string;
  decision_delta: number;
  reasoning: string;
}

interface IntegrationResult {
  integration_id: string;
  evidence_id: string;
  cycle_number: number;
  hypothesis_id: string;
  predicted_outcome: string;
  observed_outcome: string;
  observed_delta: number | null;
  verdict: string;
  explanation: string;
  forecast_result?: string;
  endpoint_role?: string;
  control_status?: string;
  units?: string;
  reason_codes?: string[];
}

interface InterpretationEvent {
  event_id: string;
  cycle_number: number;
  summary: string;
  new_hypotheses_added: string[];
  unresolved_uncertainties: string[];
  abstention_recommended: boolean;
  abstention_reason: string;
  caveat: string;
}

interface RuntimeEvent {
  cycle_number: number;
  node_name: string;
  event_type: string;
  message: string;
  timestamp_utc: string;
}

interface LlmCall {
  cycle_number: number;
  role: string;
  model_id: string;
  prompt_hash: string;
  input_tokens: number | null;
  output_tokens: number | null;
  thought_tokens?:number|null;
  total_tokens?:number|null;
  latency_ms: number;
  status: string;
  error_message?: string | null;
  timestamp_utc: string;
}

interface BenchmarkRun {
  benchmark_id: string;
  scenario_id: string;
  strategy_name: string;
  cost_used: number;
  time_used_hr: number;
  experiments_run: number;
  llm_calls_used: number;
  resolved_correctly: boolean;
  caught_confounder_or_unexpected: boolean;
  false_elimination: boolean;
  abstained_appropriately: boolean;
  distinctions_per_cost: number;
}

interface ExperimentRequestPayload {
  request_id: string;
  protocol_id: string;
  title: string;
  sample_id: string;
  cell_id: string;
  run_order: number;
  observable_name: string;
  observable_unit: string;
  expected_cost: number;
  expected_duration_hr: number;
  prediction_version: number;
  ranking_justification: string;
  intervention_params: Record<string, unknown>;
  controls_required: string[];
  stop_conditions: string[];
}

interface PendingInterrupt {
  type: "experiment_approval" | "manual_evidence_required";
  request: ExperimentRequestPayload;
  frozen_predictions?: Array<{
    hypothesis_id: string;
    expected_outcome: string;
    decision_delta: number;
    reasoning: string;
  }>;
  scores?: Array<{
    protocol_id: string;
    feasible: boolean;
    forced_control_priority: boolean;
    equivalence_groups_separated: number;
    pairwise_splits: number;
    total_pairs: number;
    predicted_by_hypothesis: Record<string, string>;
    expected_cost: number;
    expected_duration_hr: number;
    composite_score: number;
    justification: string;
  }>;
}

interface PhysicalParameterRangeSpec {
  min: number;
  max: number;
  distribution: string;
  unit: string;
  description: string;
  consistency_note?: string;
}

interface RevealedEnvironment {
  seed: number;
  parameters: Record<string, number>;
  assumed_ranges: Record<string, PhysicalParameterRangeSpec>;
  sampling_notes: string;
}

export interface CampaignSnapshot {
  campaign: CampaignConfig;
  revealed_environment: RevealedEnvironment | null;
  revealed_scenario: {
    scenario_id: string;
    description: string;
    ground_truth_label: string;
  } | null;
  pending_interrupt: PendingInterrupt | null;
  pause?: {message:string; retry_at:number; retry_after_ms?:number; auto_retry:boolean; stage:string};
  focused_hypothesis_ids?: string[];
  shortlisted_protocol_ids?: string[];
  hypotheses: HypothesisRecord[];
  hypothesis_history: HypothesisRecord[];
  evidence: EvidenceRecord[];
  frozen_predictions: FrozenPrediction[];
  integration_results: IntegrationResult[];
  claim_updates?: Array<{
    hypothesis_id: string;
    status: string;
    relative_support_label: string;
    reason_codes: string[];
    control_status: string;
    deterministic_summary: string;
  }>;
  question_state?: {
    campaign_id: string;
    question: string;
    status: string;
    resolved: boolean;
    post_transfer_o2_resolved: boolean;
    active_claim_ids: string[];
    rejected_claim_ids: string[];
    unresolved_claim_ids: string[];
    discrepancies_flagged: Array<{
      evidence_id: string;
      protocol_id: string;
      observable_name: string;
      observed_value: number | null;
      uncertainty: number | null;
      baseline_value: number | null;
      units: string;
      control_status: string;
      reason_codes: string[];
      summary: string;
    }>;
    observed_quantities: Array<{
      evidence_id: string;
      protocol_id: string;
      observable_name: string;
      observable_value: number | null;
      uncertainty: number | null;
      baseline_value: number | null;
      units: string;
      control_status: string;
      endpoint_role: string;
      scope: string;
    }>;
    reason_codes: string[];
    bounded_conclusion: string;
  };
  interpretation_events: InterpretationEvent[];
  runtime_events: RuntimeEvent[];
  llm_calls: LlmCall[];
}

interface StatusResponse {
  has_gemini_key: boolean;
  default_model: string;
  testbed: TestbedSpec;
}

async function readFileAsText(file: File): Promise<string> {
  return await file.text();
}

export default function App() {
  const [authToken, setAuthToken] = useState<string | null>(null);
  const [authMode, setAuthMode] = useState<
    "env_passcode" | "claimed_passcode" | "setup_required" | null
  >(null);
  const [authPasscode, setAuthPasscode] = useState("");
  const [authConfirm, setAuthConfirm] = useState("");
  const [authError, setAuthError] = useState<string | null>(null);
  const [authBusy, setAuthBusy] = useState(false);

  const [status, setStatus] = useState<StatusResponse | null>(null);
  const [campaigns, setCampaigns] = useState<CampaignConfig[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [snapshot, setSnapshot] = useState<CampaignSnapshot | null>(null);
  const [benchmarkRuns, setBenchmarkRuns] = useState<BenchmarkRun[]>([]);

  // Campaign setup state
  const [question, setQuestion] = useState(
    "Why does Fe enhance apparent oxygen evolution performance of nickel-based electrodes, and does that advantage persist after transfer to purified low-Fe electrolyte?",
  );
  const [providerType, setProviderType] = useState<
    "simulator" | "historical_replay" | "manual_upload"
  >("simulator");
  const [modelId, setModelId] = useState("gemini-3.5-flash-lite");
  const [costBudget, setCostBudget] = useState(12.0);
  const [timeBudget, setTimeBudget] = useState(16.0);
  const [maxCycles, setMaxCycles] = useState(3);
  const [replayFile, setReplayFile] = useState<File | null>(null);
  const [litFile, setLitFile] = useState<File | null>(null);

  // Interaction state
  const [frame, setFrame] = useState<LiveFrame | null>(null);
  const [runningSince, setRunningSince] = useState<number>();
  const [busyMessage, setBusyMessage] = useState<string | null>(null);
  const [setupError, setSetupError] = useState<string | null>(null);
  const [workspaceError, setWorkspaceError] = useState<string | null>(null);
  const [revealTruth, setRevealTruth] = useState(false);

  // Approval controls
  const [operatorNote, setOperatorNote] = useState("");
  const [modProto, setModProto] = useState("");
  const [modOverrideJson, setModOverrideJson] = useState("{}");

  // Manual upload controls
  const [manualMissing, setManualMissing] = useState(false);
  const [manualObsVal, setManualObsVal] = useState("0.0");
  const [manualBaseVal, setManualBaseVal] = useState("");
  const [manualUnc, setManualUnc] = useState("");
  const [manualCondConfirmed, setManualCondConfirmed] = useState(false);
  const [manualLod, setManualLod] = useState("0.0");
  const [manualBelowLod, setManualBelowLod] = useState(false);
  const [manualCtrl, setManualCtrl] = useState("not_applicable");
  const [manualSrc, setManualSrc] = useState("");
  const [manualFlags, setManualFlags] = useState("");

  // Benchmark controls
  const [benchmarkScenarioIds, setBenchmarkScenarioIds] = useState<string[]>(
    [],
  );
  const [benchScenarios, setBenchScenarios] = useState<string[]>([]);
  const [benchCost, setBenchCost] = useState(12.0);
  const [benchTime, setBenchTime] = useState(16.0);
  const [benchMsg, setBenchMsg] = useState<string | null>(null);

  const apiFetch = useCallback(
    async (inputUrl: string, init?: RequestInit): Promise<Response> => {
      const headers = new Headers(init?.headers ?? {});
      if (authToken) {
        headers.set("Authorization", `Bearer ${authToken}`);
      }
      const res = await fetch(inputUrl, { ...init, headers });
      if (res.status === 401) {
        setAuthToken(null);
        setStatus(null);
        setSnapshot(null);
      }
      return res;
    },
    [authToken],
  );

  const loadAuthStatus = useCallback(async () => {
    try {
      const res = await fetch("/api/auth/status");
      if (res.ok) {
        const data = await res.json();
        setAuthMode(data.auth_mode);
      }
    } catch {
      setAuthError("Unable to reach server.");
    }
  }, []);

  const loadInitial = useCallback(async () => {
    if (!authToken) return;
    const [stRes, cmpRes, bmkRes] = await Promise.all([
      apiFetch("/api/status"),
      apiFetch("/api/campaigns"),
      apiFetch("/api/benchmarks"),
    ]);
    if (stRes.ok) {
      const st: StatusResponse = await stRes.json();
      setStatus(st);
      setModelId(st.default_model);
    }
    if (cmpRes.ok) {
      const data = await cmpRes.json();
      setCampaigns(data.campaigns);
    }
    if (bmkRes.ok) {
      const data = await bmkRes.json();
      setBenchmarkRuns(data.runs);
      const ids: string[] = Array.isArray(data.benchmark_scenarios)
        ? data.benchmark_scenarios
        : [];
      setBenchmarkScenarioIds(ids);
      setBenchScenarios(ids);
    }
  }, [authToken, apiFetch]);

  const loadCampaign = useCallback(
    async (cid: string, reveal: boolean) => {
      if (!authToken) return;
      const res = await apiFetch(
        `/api/campaigns/${encodeURIComponent(cid)}?reveal=${reveal ? "true" : "false"}`,
      );
      if (res.ok) {
        const data: CampaignSnapshot = await res.json();
        if(data.pause && data.pause.retry_after_ms!=null) data.pause.retry_at=Date.now()+data.pause.retry_after_ms;
        setSnapshot(data);
        const intr = data.pending_interrupt;
        if (intr?.request) {
          setModProto(intr.request.protocol_id);
          setManualSrc(`lab://${intr.request.sample_id}`);
        }
      }
    },
    [authToken, apiFetch],
  );

  useEffect(() => {
    loadAuthStatus();
  }, [loadAuthStatus]);

  useEffect(() => {
    if (authToken) {
      loadInitial().catch((err) =>
        setWorkspaceError(
          `Unable to load the application: ${err instanceof Error ? err.message : String(err)}`,
        ),
      );
    }
  }, [authToken, loadInitial]);

  useEffect(() => {
    if (activeId && authToken) {
      loadCampaign(activeId, revealTruth).catch((err) =>
        setWorkspaceError(
          `Unable to load the selected campaign: ${err instanceof Error ? err.message : String(err)}`,
        ),
      );
    } else {
      setSnapshot(null);
    }
  }, [activeId, authToken, revealTruth, loadCampaign]);

  async function handleAuthSubmit(e: React.FormEvent) {
    e.preventDefault();
    setAuthError(null);
    if (authMode === "setup_required") {
      if (authPasscode.length < 8) {
        setAuthError("Passcode must be at least 8 characters.");
        return;
      }
      if (authPasscode !== authConfirm) {
        setAuthError("Passcodes do not match.");
        return;
      }
    }
    setAuthBusy(true);
    try {
      const endpoint =
        authMode === "setup_required" ? "/api/auth/setup" : "/api/auth/login";
      const res = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ passcode: authPasscode }),
      });
      const data = await res.json();
      if (!res.ok) {
        setAuthError(data.error || "Authentication failed.");
        await loadAuthStatus();
        return;
      }
      setAuthToken(data.token);
      setAuthMode(data.auth_mode);
      setAuthPasscode("");
      setAuthConfirm("");
    } catch (err) {
      setAuthError(err instanceof Error ? err.message : String(err));
    } finally {
      setAuthBusy(false);
    }
  }

  async function handleLogout() {
    try {
      if (authToken) {
        await apiFetch("/api/auth/logout", { method: "POST" });
      }
    } finally {
      setAuthToken(null);
      setStatus(null);
      setSnapshot(null);
      setActiveId(null);
      setFrame(null);
      setRunningSince(undefined);
      setRevealTruth(false);
      await loadAuthStatus();
    }
  }

  async function handleExportAudit(cid: string) {
    setWorkspaceError(null);
    try {
      const res = await apiFetch(
        `/api/campaigns/${encodeURIComponent(cid)}/export`,
      );
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        setWorkspaceError(errData.error || "Failed to export audit JSON.");
        return;
      }
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `discovery_audit_${cid}.json`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    } catch (err) {
      setWorkspaceError(err instanceof Error ? err.message : String(err));
    }
  }

  async function runCampaign(url: string, payload: object) {
    const res = await apiFetch(url, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "application/x-ndjson",
      },
      body: JSON.stringify(payload),
    });
    return readCampaign(res, setFrame);
  }

  function beginOperation(message: string) {
    setFrame(null);
    setBusyMessage(message);
    setRunningSince(Date.now());
    window.scrollTo(0, 0);
  }

  async function handleStartCampaign(e: React.FormEvent) {
    e.preventDefault();
    setSetupError(null);
    setWorkspaceError(null);
    setRevealTruth(false);
    beginOperation("Creating campaign…");

    try {
      const payload: Record<string, unknown> = {
        scientific_question: question,
        provider_type: providerType,
        model_id: modelId,
        cost_budget: costBudget,
        time_budget: timeBudget,
        max_cycles: maxCycles,
      };
      if (providerType === "historical_replay") {
        if (!replayFile) {
          setSetupError("Upload a CSV or JSON replay file first.");
          setBusyMessage(null);
          return;
        }
        payload.replay_file = {
          name: replayFile.name,
          content: await readFileAsText(replayFile),
        };
      }
      if (litFile) {
        payload.literature_file = {
          name: litFile.name,
          content: await readFileAsText(litFile),
        };
      }

      const cid = await runCampaign("/api/campaigns", payload);
      const cmpRes = await apiFetch("/api/campaigns");
      if (cmpRes.ok) {
        const listData = await cmpRes.json();
        setCampaigns(listData.campaigns);
      }
      await loadCampaign(cid, false);
      setActiveId(cid);
      setFrame(null);
    } catch (err) {
      setWorkspaceError(err instanceof Error ? err.message : String(err));
    } finally {
      setRunningSince(undefined);
      setBusyMessage(null);
    }
  }

  async function handleResume(
    payload: Record<string, unknown>,
    spinnerMsg: string,
    manualRow?: Record<string, unknown>,
  ) {
    if (!activeId) return;
    setWorkspaceError(null);
    beginOperation(spinnerMsg);
    try {
      await runCampaign(
        `/api/campaigns/${encodeURIComponent(activeId)}/resume`,
        { payload, manual_row: manualRow },
      );
      const cmpRes = await apiFetch("/api/campaigns");
      if (cmpRes.ok) {
        const listData = await cmpRes.json();
        setCampaigns(listData.campaigns);
      }
      setOperatorNote("");
      await loadCampaign(activeId, revealTruth);
      setFrame(null);
    } catch (err) {
      setWorkspaceError(err instanceof Error ? err.message : String(err));
    } finally {
      setRunningSince(undefined);
      setBusyMessage(null);
    }
  }

  async function handleModifySubmit() {
    if (!snapshot?.pending_interrupt) return;
    try {
      const parsed = JSON.parse(modOverrideJson || "{}");
      await handleResume(
        {
          action: "modify",
          protocol_id:
            modProto || snapshot.pending_interrupt.request.protocol_id,
          override_params: parsed,
          note: operatorNote,
        },
        "Regenerating frozen predictions for modified request...",
      );
    } catch (err) {
      setWorkspaceError(
        `Invalid override JSON: ${err instanceof Error ? err.message : String(err)}`,
      );
    }
  }

  async function handleManualSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!snapshot?.pending_interrupt) return;
    const req = snapshot.pending_interrupt.request;
    const row: Record<string, unknown> = {
      request_id: req.request_id,
      protocol_id: req.protocol_id,
      observable_name: req.observable_name,
      observable_unit: req.observable_unit,
      observable_value: manualMissing ? null : Number(manualObsVal),
      baseline_value:
        manualBaseVal.trim() === "" ? null : Number(manualBaseVal),
      uncertainty: manualUnc.trim() === "" ? null : Number(manualUnc),
      operating_conditions: manualCondConfirmed ? req.intervention_params : {},
      detection_limit: Number(manualLod) > 0 ? Number(manualLod) : null,
      below_lod: manualBelowLod,
      control_passed:
        manualCtrl === "not_applicable" ? null : manualCtrl === "passed",
      source_locator: manualSrc || `lab://${req.sample_id}`,
      quality_flags: manualFlags,
    };
    await handleResume(
      { uploaded: true },
      "Ingesting empirical observation & updating hypotheses...",
      row,
    );
  }

  async function handleRunBenchmarks() {
    setBenchMsg(null);
    setFrame(null);
    setWorkspaceError(null);
    if (benchScenarios.length === 0) {
      setWorkspaceError("Select at least one scenario.");
      return;
    }
    setBusyMessage("Running matched-budget scenarios...");
    try {
      const res = await apiFetch("/api/benchmarks/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          scenarios: benchScenarios,
          cost_budget: benchCost,
          time_budget_hr: benchTime,
          include_llm: false,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        setWorkspaceError(data.error || "Benchmark failed.");
        return;
      }
      setBenchmarkRuns(data.runs);
      setBenchMsg(`Completed ${data.new_runs.length} benchmark run(s).`);
    } catch (err) {
      setWorkspaceError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyMessage(null);
    }
  }

  function renderBenchmarksPanel() {
    const byStrat = new Map<string, number[]>();
    for (const r of benchmarkRuns) {
      const list = byStrat.get(r.strategy_name) ?? [];
      list.push(r.distinctions_per_cost);
      byStrat.set(r.strategy_name, list);
    }
    const chartData = Array.from(byStrat.entries()).map(([strategy, vals]) => ({
      strategy,
      avg: vals.reduce((a, b) => a + b, 0) / vals.length,
    }));
    const maxAvg = Math.max(...chartData.map((d) => d.avg), 0.1);

    return (
      <div>
        <h2>Matched-Budget Benchmarking Across Hidden Scenarios</h2>
        <div className="caption">
          Compares fixed factorial design, standalone Gemini, and the six-layer
          orchestrator under identical cost/time budgets against hidden
          ground-truth scenarios.
        </div>

        <div className="field">
          <label>Scenarios to benchmark</label>
          <div style={{ display: "flex", flexWrap: "wrap", gap: "0.75rem" }}>
            {benchmarkScenarioIds.map((sid) => (
              <label
                key={sid}
                className="checkbox-row"
                style={{ marginBottom: 0 }}
              >
                <input
                  type="checkbox"
                  checked={benchScenarios.includes(sid)}
                  onChange={(e) => {
                    if (e.target.checked)
                      setBenchScenarios([...benchScenarios, sid]);
                    else
                      setBenchScenarios(
                        benchScenarios.filter((s) => s !== sid),
                      );
                  }}
                />
                <span>{sid}</span>
              </label>
            ))}
          </div>
        </div>

        <div className="grid-2" style={{ maxWidth: 520 }}>
          <div className="field">
            <label>Benchmark cost budget</label>
            <input
              type="number"
              min={4}
              max={30}
              step={1}
              value={benchCost}
              onChange={(e) => setBenchCost(Number(e.target.value))}
            />
          </div>
          <div className="field">
            <label>Benchmark time budget (hr)</label>
            <input
              type="number"
              min={4}
              max={40}
              step={1}
              value={benchTime}
              onChange={(e) => setBenchTime(Number(e.target.value))}
            />
          </div>
        </div>

        <label className="checkbox-row">
          <input
            type="checkbox"
            checked={false}
            disabled
          />
          <span>
            Live Gemini benchmark disabled in quota-safe pilot mode
          </span>
        </label>

        <button
          className="btn btn-primary"
          disabled={Boolean(busyMessage)}
          onClick={handleRunBenchmarks}
        >
          Run Benchmark Suite
        </button>

        {benchMsg && <div className="banner banner-success">{benchMsg}</div>}

        {benchmarkRuns.length > 0 ? (
          <>
            <div className="table-wrap" style={{ marginTop: "1rem" }}>
              <table>
                <thead>
                  <tr>
                    <th>scenario</th>
                    <th>strategy</th>
                    <th>cost_used</th>
                    <th>time_hr</th>
                    <th>experiments</th>
                    <th>llm_calls</th>
                    <th>resolved</th>
                    <th>caught_special</th>
                    <th>false_elim</th>
                    <th>abstained_ok</th>
                    <th>dist_per_cost</th>
                  </tr>
                </thead>
                <tbody>
                  {benchmarkRuns.map((r) => (
                    <tr key={r.benchmark_id}>
                      <td>{r.scenario_id}</td>
                      <td>{r.strategy_name}</td>
                      <td>{r.cost_used}</td>
                      <td>{r.time_used_hr}</td>
                      <td>{r.experiments_run}</td>
                      <td>{r.llm_calls_used}</td>
                      <td>{String(r.resolved_correctly)}</td>
                      <td>{String(r.caught_confounder_or_unexpected)}</td>
                      <td>{String(r.false_elimination)}</td>
                      <td>{String(r.abstained_appropriately)}</td>
                      <td>{r.distinctions_per_cost}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <h3>Average Distinctions Resolved per Cost Unit</h3>
            <div className="bar-chart">
              {chartData.map((d) => (
                <div key={d.strategy} className="bar-row">
                  <div className="bar-label">{d.strategy}</div>
                  <div className="bar-track">
                    <div
                      className="bar-fill"
                      style={{ width: `${(d.avg / maxAvg) * 100}%` }}
                    />
                  </div>
                  <div style={{ width: 60, textAlign: "right" }}>
                    {d.avg.toFixed(3)}
                  </div>
                </div>
              ))}
            </div>
          </>
        ) : (
          <div className="caption" style={{ marginTop: "0.75rem" }}>
            No benchmark runs persisted yet.
          </div>
        )}
      </div>
    );
  }

  function renderInterruptPanel(intr: PendingInterrupt) {
    const req = intr.request;
    if (intr.type === "experiment_approval") {
      const frozen = intr.frozen_predictions ?? [];
      const protocols = status?.testbed.baseline_protocols ?? [];

      return (
        <div>
          <header>
            <h2>Proposed experiment</h2>
            <small>Prediction v{req.prediction_version}</small>
          </header>
          <strong>{req.title}</strong>
          <p>
            {req.expected_cost} cost units · {req.expected_duration_hr} h ·{" "}
            {req.observable_unit}
          </p>
          <details className="expander" open>
            <summary>Why this experiment?</summary>
            <p>{req.ranking_justification}</p>
            <small>
              {req.protocol_id} · {req.observable_name}
            </small>
          </details>
          <details className="expander" open>
            <summary>Frozen predictions ({frozen.length})</summary>
            {frozen.map((f) => (
              <div className="prediction" key={f.hypothesis_id}>
                <strong>
                  {f.hypothesis_id} · {f.expected_outcome.replaceAll("_", " ")}
                </strong>{" "}
                · Δ {f.decision_delta} {req.observable_unit}
                <p>{f.reasoning}</p>
              </div>
            ))}
          </details>
          <details className="expander">
            <summary>Conditions, controls and stop criteria</summary>
            <p>
              {req.sample_id} · {req.cell_id} · Run {req.run_order}
            </p>
            <dl>
              {Object.entries(req.intervention_params).map(([key, val]) => (
                <div key={key}>
                  <dt>{key.replaceAll("_", " ")}</dt>
                  <dd>{String(val)}</dd>
                </div>
              ))}
            </dl>
            <h3>Required controls</h3>
            <ul>
              {req.controls_required.map((v) => (
                <li key={v}>{v.replaceAll("_", " ")}</li>
              ))}
            </ul>
            <h3>Stop criteria</h3>
            <ul>
              {req.stop_conditions.map((v) => (
                <li key={v}>{v}</li>
              ))}
            </ul>
          </details>
          <div className="field">
            <label>Operator note (saved to audit log)</label>
            <input
              type="text"
              value={operatorNote}
              onChange={(e) => setOperatorNote(e.target.value)}
              placeholder="Optional note..."
            />
          </div>

          <div className="actions">
            <button
              className="btn btn-primary"
              disabled={Boolean(busyMessage)}
              onClick={() =>
                handleResume(
                  { action: "approve", note: operatorNote },
                  "Executing blind provider & integrating evidence...",
                )
              }
            >
              Approve & Execute
            </button>
            <button
              className="btn"
              disabled={Boolean(busyMessage)}
              onClick={() =>
                handleResume(
                  { action: "reject", note: operatorNote },
                  "Selecting next best feasible alternative...",
                )
              }
            >
              Reject Proposal
            </button>
            <button
              className="btn"
              disabled={Boolean(busyMessage)}
              onClick={() =>
                handleResume(
                  { action: "abort", note: operatorNote },
                  "Stopping campaign...",
                )
              }
            >
              Abort Campaign
            </button>
          </div>

          <details className="expander">
            <summary>Edit protocol and parameters</summary>
            <div className="field" style={{ marginTop: "0.5rem" }}>
              <label>Switch protocol</label>
              <select
                value={modProto}
                onChange={(e) => setModProto(e.target.value)}
              >
                {protocols.filter(p=>p.level!==0).map((p) => (
                  <option key={p.protocol_id} value={p.protocol_id}>
                    {p.protocol_id}
                  </option>
                ))}
              </select>
            </div>
            <div className="field">
              <label>Optional JSON parameter overrides</label>
              <textarea
                rows={3}
                value={modOverrideJson}
                onChange={(e) => setModOverrideJson(e.target.value)}
              />
            </div>
            <button
              className="btn"
              disabled={Boolean(busyMessage)}
              onClick={handleModifySubmit}
            >
              Modify & Re-predict
            </button>
          </details>
        </div>
      );
    }

    return (
      <div>
        <h2>Manual Laboratory Evidence Required</h2>
        <div className="banner banner-warn">
          Approved request <code>{req.request_id}</code> (
          <code>{req.protocol_id}</code>) awaits empirical data for{" "}
          <code>{req.observable_name}</code> ({req.observable_unit}).
        </div>
        <form onSubmit={handleManualSubmit}>
          <label className="checkbox-row">
            <input
              type="checkbox"
              checked={manualMissing}
              onChange={(e) => setManualMissing(e.target.checked)}
            />
            <span>Mark observation as missing / failed run</span>
          </label>
          <div className="grid-3">
            <div className="field">
              <label>Observed value</label>
              <input
                type="number"
                step="any"
                value={manualObsVal}
                onChange={(e) => setManualObsVal(e.target.value)}
              />
            </div>
            <div className="field">
              <label>Measured/reference baseline (blank if unknown)</label>
              <input
                type="number"
                step="any"
                value={manualBaseVal}
                onChange={(e) => setManualBaseVal(e.target.value)}
              />
            </div>
            <div className="field">
              <label>Reported uncertainty (1 sigma; blank if unknown)</label>
              <input
                type="number"
                step="any"
                min={0}
                value={manualUnc}
                onChange={(e) => setManualUnc(e.target.value)}
              />
            </div>
          </div>
          <label className="checkbox-row">
            <input
              type="checkbox"
              checked={manualCondConfirmed}
              onChange={(e) => setManualCondConfirmed(e.target.checked)}
            />
            <span>
              I confirm the approved conditions and units match the measured
              data
            </span>
          </label>
          <div className="grid-3">
            <div className="field">
              <label>Detection limit (LOD)</label>
              <input
                type="number"
                step="any"
                min={0}
                value={manualLod}
                onChange={(e) => setManualLod(e.target.value)}
              />
            </div>
            <div className="field">
              <label>Control / blank status</label>
              <select
                value={manualCtrl}
                onChange={(e) => setManualCtrl(e.target.value)}
              >
                <option value="not_applicable">not_applicable</option>
                <option value="passed">passed</option>
                <option value="failed">failed</option>
              </select>
            </div>
            <div className="field">
              <label>Source locator</label>
              <input
                type="text"
                value={manualSrc}
                onChange={(e) => setManualSrc(e.target.value)}
              />
            </div>
          </div>
          <label className="checkbox-row">
            <input
              type="checkbox"
              checked={manualBelowLod}
              onChange={(e) => setManualBelowLod(e.target.checked)}
            />
            <span>Signal below LOD</span>
          </label>
          <div className="field">
            <label>Quality flags (semicolon-separated)</label>
            <input
              type="text"
              value={manualFlags}
              onChange={(e) => setManualFlags(e.target.value)}
            />
          </div>
          <button
            type="submit"
            className="btn btn-primary"
            disabled={Boolean(busyMessage)}
          >
            Ingest Manual Evidence & Resume
          </button>
        </form>
      </div>
    );
  }

  const paused = snapshot?.pause;
  const [pauseNow,setPauseNow]=useState(Date.now);
  useEffect(()=>{
    if(!paused||!activeId||busyMessage||frame||!authToken)return;
    setPauseNow(Date.now());
    const interval=setInterval(()=>setPauseNow(Date.now()),1000);
    const timer=paused.auto_retry?setTimeout(()=>{
      void handleResume({action:"continue"},"Resuming saved reasoning stage…");
    },Math.max(300,paused.retry_at-Date.now()+200)):undefined;
    return ()=>{clearInterval(interval);if(timer!==undefined)clearTimeout(timer);};
  },[paused,activeId,busyMessage,frame,authToken]);

  const cfg = snapshot?.campaign;

  if (!authToken) {
    const isSetup = authMode === "setup_required";
    return (
      <div className="main" style={{ maxWidth: 480, margin: "4rem auto" }}>
        <h1>Materials Discovery Orchestrator</h1>
        <div className="caption" style={{ marginBottom: "1rem" }}>
          {isSetup
            ? "First-run setup: claim the operator passcode to protect campaigns and benchmarks."
            : "Enter the operator passcode to access campaigns and benchmarks."}
        </div>
        <form onSubmit={handleAuthSubmit}>
          <div className="field">
            <label>
              {isSetup
                ? "Create operator passcode (min 8 characters)"
                : "Operator passcode"}
            </label>
            <input
              type="password"
              value={authPasscode}
              onChange={(e) => setAuthPasscode(e.target.value)}
              autoComplete={isSetup ? "new-password" : "current-password"}
              required
            />
          </div>
          {isSetup && (
            <div className="field">
              <label>Confirm operator passcode</label>
              <input
                type="password"
                value={authConfirm}
                onChange={(e) => setAuthConfirm(e.target.value)}
                autoComplete="new-password"
                required
              />
            </div>
          )}
          <button
            type="submit"
            className="btn btn-primary btn-full"
            disabled={authBusy || authMode === null}
          >
            {authBusy
              ? "Verifying..."
              : isSetup
                ? "Claim Passcode & Enter"
                : "Sign In"}
          </button>
        </form>
        {authError && <div className="banner banner-error">{authError}</div>}
      </div>
    );
  }

  const displayed = frame?.campaign ?? cfg;
  const isStarting = Boolean(runningSince && !frame && !activeId);

  return (
    <main className="main workspace">
      <header className="workspace-header">
        <h1>Materials Discovery Orchestrator</h1>
        <div className="workspace-actions">
          {(campaigns.length > 0 || displayed) && (
            <select
              aria-label="Campaign history"
              disabled={Boolean(busyMessage)}
              value=""
              onChange={(e) => {
                if (!e.target.value || e.target.value === activeId) return;
                setRevealTruth(false);
                setFrame(null);
                setSnapshot(null);
                setWorkspaceError(null);
                setActiveId(e.target.value || null);
              }}
            >
              <option value="" disabled>
                Campaign history
              </option>
              {campaigns.map((c) => (
                <option key={c.campaign_id} value={c.campaign_id}>
                  {c.scientific_question.slice(0, 55)} · {c.status}
                </option>
              ))}
            </select>
          )}
          {displayed && !busyMessage && (
            <button
              className="btn"
              onClick={() => {
                setActiveId(null);
                setSnapshot(null);
                setFrame(null);
                setRevealTruth(false);
                setWorkspaceError(null);
              }}
            >
              New campaign
            </button>
          )}
          <button
            type="button"
            className="btn"
            disabled={Boolean(busyMessage)}
            onClick={handleLogout}
          >
            Sign out
          </button>
        </div>
      </header>

      {busyMessage && !frame && (
        <div className="banner banner-info" role="status">
          {busyMessage}
        </div>
      )}
      {workspaceError && (
        <div className="banner banner-error" role="alert">
          {workspaceError}
        </div>
      )}
      {displayed && (
        <div className="campaign-question">
          <div className="eyebrow">
            {displayed.provider_type === "simulator"
              ? "Synthetic Ni–Fe observations"
              : displayed.provider_type.replaceAll("_", " ")}{" "}
            · {displayed.model_id}
          </div>
          <h2>{displayed.scientific_question}</h2>
        </div>
      )}
      {frame ? (
        <>
          <Dashboard
            key={frame.campaign.campaign_id}
            data={frame}
            runningSince={runningSince}
            failed={!runningSince}
            testbed={status?.testbed}
          />
          {!runningSince && (
            <button
              className="btn"
              onClick={async () => {
                const cid = frame.campaign.campaign_id;
                setActiveId(cid);
                await loadCampaign(cid, false);
                setFrame(null);
                const list = await apiFetch("/api/campaigns");
                if (list.ok) setCampaigns((await list.json()).campaigns);
              }}
            >
              Inspect saved campaign
            </button>
          )}
        </>
      ) : cfg && snapshot ? (
        <>
          {paused && !runningSince && (
            <section className="panel" style={{marginBottom:12}} role="status">
              <h2>Campaign paused · {paused.stage.replaceAll("_"," ")}</h2>
              <p>{paused.message}</p>
              <p className="caption">{pauseNow < paused.retry_at ? `Next allowed request in ${Math.ceil((paused.retry_at-pauseNow)/1000)} s.` : "Ready to resume."} {paused.auto_retry ? "Automatically resumes while this campaign is open." : "Manual resume required."}</p>
              <div className="actions audit-actions">
                <button className="btn btn-primary" disabled={pauseNow < paused.retry_at || Boolean(busyMessage)} onClick={()=>handleResume({action:"continue"},"Resuming checkpoint…")}>Resume investigation</button>
                <button className="btn" disabled={Boolean(busyMessage)} onClick={()=>handleResume({action:"abort"},"Stopping campaign…")}>Abort Campaign</button>
              </div>
            </section>
          )}
          {!runningSince && (
            <Dashboard
              data={snapshot}
              pending={snapshot.pending_interrupt}
              testbed={status?.testbed}
            >
              {snapshot.pending_interrupt && (
                <article id="next-action" className="panel proposal">
                  {renderInterruptPanel(snapshot.pending_interrupt)}
                </article>
              )}
            </Dashboard>
          )}
          {!runningSince && (
            <>
              {cfg.provider_type === "simulator" && (
                <div style={{ marginBottom: "0.75rem" }}>
                  {cfg.status === "active" ? (
                    <div className="caption">
                      Simulator parameters remain hidden until this campaign
                      ends.
                    </div>
                  ) : snapshot?.revealed_environment ? (
                    <details className="expander">
                      <summary>
                        Simulator parameters (seed:{" "}
                        <code>{snapshot.revealed_environment.seed}</code>)
                      </summary>
                      <div
                        className="caption"
                        style={{ marginBottom: "0.5rem" }}
                      >
                        {snapshot.revealed_environment.sampling_notes}
                      </div>
                      <div className="table-wrap">
                        <table>
                          <thead>
                            <tr>
                              <th>parameter</th>
                              <th>sampled_value</th>
                              <th>unit</th>
                              <th>assumed_range</th>
                              <th>distribution</th>
                              <th>description</th>
                            </tr>
                          </thead>
                          <tbody>
                            {Object.entries(
                              snapshot.revealed_environment.parameters,
                            ).map(([paramKey, paramVal]) => {
                              const spec =
                                snapshot.revealed_environment?.assumed_ranges[
                                  paramKey
                                ];
                              return (
                                <tr key={paramKey}>
                                  <td>
                                    <code>{paramKey}</code>
                                  </td>
                                  <td>{paramVal}</td>
                                  <td>{spec?.unit ?? ""}</td>
                                  <td>
                                    {spec ? `[${spec.min}, ${spec.max}]` : ""}
                                  </td>
                                  <td>{spec?.distribution ?? ""}</td>
                                  <td>{spec?.description ?? ""}</td>
                                </tr>
                              );
                            })}
                          </tbody>
                        </table>
                      </div>
                    </details>
                  ) : snapshot?.revealed_scenario ? (
                    <div className="caption">
                      Revealed benchmark scenario:{" "}
                      <code>{snapshot.revealed_scenario.scenario_id}</code> —{" "}
                      {snapshot.revealed_scenario.ground_truth_label} (synthetic
                      ODE evidence only).
                    </div>
                  ) : (
                    <button
                      type="button"
                      className="btn"
                      onClick={() => setRevealTruth(true)}
                    >
                      Reveal Hidden Physical Parameters
                    </button>
                  )}
                </div>
              )}

              <details className="expander secondary-tools">
                <summary>Full scientific audit trail</summary>
                <div className="actions audit-actions">
                  <button
                    type="button"
                    className="btn"
                    onClick={() => handleExportAudit(cfg.campaign_id)}
                  >
                    Export audit JSON
                  </button>
                </div>
                {snapshot && (
                  <div>
                    <h2>
                      Immutable Evidence Records ({snapshot.evidence.length})
                    </h2>
                    {snapshot.evidence.length > 0 ? (
                      <div className="table-wrap">
                        <table>
                          <thead>
                            <tr>
                              <th>run</th>
                              <th>req</th>
                              <th>origin</th>
                              <th>cell</th>
                              <th>observable</th>
                              <th>value</th>
                              <th>baseline</th>
                              <th>unc</th>
                              <th>LOD</th>
                              <th>below_lod</th>
                              <th>ctrl_pass</th>
                              <th>flags</th>
                              <th>source</th>
                            </tr>
                          </thead>
                          <tbody>
                            {snapshot.evidence.map((e) => (
                              <tr key={e.evidence_id}>
                                <td>{e.run_order}</td>
                                <td>{e.request_id}</td>
                                <td>{e.origin_type}</td>
                                <td>{e.cell_id}</td>
                                <td>{e.observable_name}</td>
                                <td>
                                  {e.observable_value === null
                                    ? "MISSING"
                                    : `${e.observable_value} ${e.observable_unit}`.trim()}
                                </td>
                                <td>{e.baseline_value ?? ""}</td>
                                <td>{e.uncertainty ?? ""}</td>
                                <td>{e.detection_limit ?? ""}</td>
                                <td>{String(e.below_lod)}</td>
                                <td>
                                  {e.control_passed === null
                                    ? ""
                                    : String(e.control_passed)}
                                </td>
                                <td>{e.quality_flags.join(", ")}</td>
                                <td>{e.source_locator}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    ) : (
                      <div className="caption">No evidence ingested yet.</div>
                    )}

                    <h2>
                      Frozen Pre-Execution Predictions (
                      {snapshot.frozen_predictions.length})
                    </h2>
                    {snapshot.frozen_predictions.length > 0 && (
                      <div className="table-wrap">
                        <table>
                          <thead>
                            <tr>
                              <th>cycle</th>
                              <th>req</th>
                              <th>pred_v</th>
                              <th>protocol</th>
                              <th>hypothesis</th>
                              <th>expected</th>
                              <th>delta</th>
                              <th>reasoning</th>
                            </tr>
                          </thead>
                          <tbody>
                            {snapshot.frozen_predictions.map((p) => (
                              <tr key={p.prediction_id}>
                                <td>{p.cycle_number}</td>
                                <td>{p.request_id}</td>
                                <td>{p.prediction_version}</td>
                                <td>{p.protocol_id}</td>
                                <td>{p.hypothesis_id}</td>
                                <td>{p.expected_outcome}</td>
                                <td>{p.decision_delta}</td>
                                <td>{p.reasoning}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}

                    <h2>
                      Deterministic Layer 3 Comparisons (
                      {snapshot.integration_results.length})
                    </h2>
                    {snapshot.integration_results.length > 0 && (
                      <div className="table-wrap">
                        <table>
                          <thead>
                            <tr>
                              <th>cycle</th>
                              <th>hyp</th>
                              <th>predicted</th>
                              <th>observed</th>
                              <th>delta</th>
                              <th>verdict</th>
                              <th>explanation</th>
                            </tr>
                          </thead>
                          <tbody>
                            {snapshot.integration_results.map((r) => (
                              <tr key={r.integration_id}>
                                <td>{r.cycle_number}</td>
                                <td>{r.hypothesis_id}</td>
                                <td>{r.predicted_outcome}</td>
                                <td>{r.observed_outcome}</td>
                                <td>{r.observed_delta ?? ""}</td>
                                <td>{r.verdict}</td>
                                <td>{r.explanation}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}

                    <details className="expander">
                      <summary>
                        Full hypothesis version history (audit provenance)
                      </summary>
                      <div className="table-wrap">
                        <table>
                          <thead>
                            <tr>
                              <th>id</th>
                              <th>v</th>
                              <th>cycle</th>
                              <th>status</th>
                              <th>origin</th>
                              <th>statement</th>
                              <th>rationale</th>
                            </tr>
                          </thead>
                          <tbody>
                            {snapshot.hypothesis_history.map((h, i) => (
                              <tr key={`${h.hypothesis_id}_${h.version}_${i}`}>
                                <td>{h.hypothesis_id}</td>
                                <td>{h.version}</td>
                                <td>{h.cycle_updated}</td>
                                <td>{h.status}</td>
                                <td>{h.origin}</td>
                                <td>{h.statement}</td>
                                <td>{h.rationale}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </details>
                  </div>
                )}

                {snapshot && (
                  <div>
                    <h2>
                      Model Interpretation Conjectures &amp; Unresolved
                      Uncertainties (LLM notes — no decision authority)
                    </h2>
                    {snapshot.interpretation_events.length > 0 ? (
                      snapshot.interpretation_events.map((ev) => (
                        <details key={ev.event_id} className="expander">
                          <summary>
                            Cycle {ev.cycle_number} (LLM conjecture) — {ev.summary.slice(0, 100)}
                          </summary>
                          <p>{ev.summary}</p>
                          {ev.new_hypotheses_added.length > 0 && (
                            <div>
                              <strong>New hypotheses added:</strong>{" "}
                              <code>
                                {JSON.stringify(ev.new_hypotheses_added)}
                              </code>
                            </div>
                          )}
                          {ev.unresolved_uncertainties.length > 0 && (
                            <div>
                              <strong>Unresolved uncertainties:</strong>
                              <ul>
                                {ev.unresolved_uncertainties.map((u, idx) => (
                                  <li key={idx}>{u}</li>
                                ))}
                              </ul>
                            </div>
                          )}
                          {ev.abstention_recommended && (
                            <div className="banner banner-warn">
                              Abstention recommended: {ev.abstention_reason}
                            </div>
                          )}
                          <div className="caption">{ev.caveat}</div>
                        </details>
                      ))
                    ) : (
                      <div className="caption">
                        No revision events yet (generated starting Cycle 2).
                      </div>
                    )}

                    <h2>Runtime Workflow Events</h2>
                    {snapshot.runtime_events.length > 0 && (
                      <div className="table-wrap">
                        <table>
                          <thead>
                            <tr>
                              <th>cycle</th>
                              <th>node</th>
                              <th>type</th>
                              <th>message</th>
                              <th>time</th>
                            </tr>
                          </thead>
                          <tbody>
                            {snapshot.runtime_events.map((r, idx) => (
                              <tr key={idx}>
                                <td>{r.cycle_number}</td>
                                <td>{r.node_name}</td>
                                <td>{r.event_type}</td>
                                <td>{r.message}</td>
                                <td>{r.timestamp_utc}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}

                    <h2>LLM Call Telemetry</h2>
                    {snapshot.llm_calls.length > 0 && (
                      <>
                        <div
                          className="metric"
                          style={{ maxWidth: 220, marginBottom: "0.75rem" }}
                        >
                          <div className="metric-label">
                            Total LLM Calls Logged
                          </div>
                          <div className="metric-value">
                            {snapshot.llm_calls.length}
                          </div>
                        </div>
                        <div className="table-wrap">
                          <table>
                            <thead>
                              <tr>
                                <th>cycle</th>
                                <th>role</th>
                                <th>model</th>
                                <th>prompt_hash</th>
                                <th>in_tok</th>
                                <th>out_tok</th>
                                <th>thought_tok</th>
                                <th>total_tok</th>
                                <th>latency_ms</th>
                                <th>status</th>
                                <th>error</th>
                              </tr>
                            </thead>
                            <tbody>
                              {snapshot.llm_calls.map((c, idx) => (
                                <tr key={idx}>
                                  <td>{c.cycle_number}</td>
                                  <td>{c.role}</td>
                                  <td>{c.model_id}</td>
                                  <td>{c.prompt_hash}</td>
                                  <td>{c.input_tokens ?? ""}</td>
                                  <td>{c.output_tokens ?? ""}</td>
                                  <td>{c.thought_tokens ?? ""}</td>
                                  <td>{c.total_tokens ?? ""}</td>
                                  <td>{c.latency_ms.toFixed(1)}</td>
                                  <td>{c.status}</td>
                                  <td>{c.error_message ?? ""}</td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </>
                    )}
                  </div>
                )}
              </details>
            </>
          )}
        </>
      ) : activeId ? (
        <p role="status" className="caption">
          Loading campaign…
        </p>
      ) : isStarting ? (
        <p className="question">{question}</p>
      ) : (
        <>
          <section className="panel setup">
            {status && !status.has_gemini_key && (
              <div className="banner banner-warn">
                Live investigations require a server-side GEMINI_API_KEY.
              </div>
            )}
            <form onSubmit={handleStartCampaign}>
              <fieldset disabled={Boolean(busyMessage)}>
                <div className="field">
                  <label htmlFor="question">Scientific question</label>
                  <textarea
                    id="question"
                    rows={3}
                    required
                    value={question}
                    onChange={(e) => setQuestion(e.target.value)}
                  />
                </div>

                <div className="grid-2 setup-source">
                  <div className="field">
                    <label htmlFor="provider">Evidence provider</label>
                    <select
                      id="provider"
                      value={providerType}
                      onChange={(e) =>
                        setProviderType(
                          e.target.value as
                            | "simulator"
                            | "historical_replay"
                            | "manual_upload",
                        )
                      }
                    >
                      <option value="simulator">
                        Ni–Fe simulator (synthetic)
                      </option>
                      <option value="historical_replay">
                        Historical dataset replay (CSV/JSON upload)
                      </option>
                      <option value="manual_upload">
                        Manual laboratory evidence
                      </option>
                    </select>
                  </div>

                  <div className="field">
                    <label htmlFor="model">Fixed Gemini model ID</label>
                    <input
                      id="model"
                      type="text"
                      value={modelId}
                      onChange={(e) => setModelId(e.target.value)}
                    />
                  </div>
                </div>
                {providerType === "simulator" && (
                  <div className="caption" style={{ marginBottom: "0.75rem" }}>
                    Physics-guided synthetic data. Hidden parameters are
                    available only after the investigation ends.
                  </div>
                )}

                <div className="grid-3">
                  <div className="field">
                    <label htmlFor="cost">Cost budget (units)</label>
                    <input
                      id="cost"
                      type="number"
                      min={2}
                      max={50}
                      step={1}
                      value={costBudget}
                      onChange={(e) => setCostBudget(Number(e.target.value))}
                    />
                  </div>
                  <div className="field">
                    <label htmlFor="duration">Time budget (hours)</label>
                    <input
                      id="duration"
                      type="number"
                      min={2}
                      max={100}
                      step={1}
                      value={timeBudget}
                      onChange={(e) => setTimeBudget(Number(e.target.value))}
                    />
                  </div>
                  <div className="field">
                    <label htmlFor="cycles">Max cycles</label>
                    <input
                      id="cycles"
                      type="number"
                      min={1}
                      max={12}
                      step={1}
                      value={maxCycles}
                      onChange={(e) => setMaxCycles(Number(e.target.value))}
                    />
                  </div>
                </div>

                {providerType === "historical_replay" && (
                  <div className="field">
                    <label htmlFor="replay">
                      Historical replay file (CSV/JSON)
                    </label>
                    <input
                      id="replay"
                      type="file"
                      accept=".csv,.json"
                      required={!replayFile}
                      onChange={(e) =>
                        setReplayFile(e.target.files?.[0] ?? null)
                      }
                    />
                    {replayFile && <small>{replayFile.name}</small>}
                  </div>
                )}

                <div className="field">
                  <label htmlFor="literature">
                    Supporting literature or notes (optional, TXT/MD)
                  </label>
                  <input
                    id="literature"
                    type="file"
                    accept=".txt,.md"
                    onChange={(e) => setLitFile(e.target.files?.[0] ?? null)}
                  />
                  {litFile && <small>{litFile.name}</small>}
                </div>

                <button
                  type="submit"
                  className="btn btn-primary start-btn"
                  disabled={
                    Boolean(busyMessage) || !status || !status.has_gemini_key
                  }
                >
                  Start Campaign
                </button>
              </fieldset>
            </form>

            {setupError && (
              <div className="banner banner-error">{setupError}</div>
            )}
          </section>
          <details className="expander secondary-tools">
            <summary>Developer tools · benchmark the discovery engine</summary>
            {renderBenchmarksPanel()}
          </details>
        </>
      )}
    </main>
  );
}
