import { useEffect, useState, type ReactNode } from "react";
import type { CampaignSnapshot, TestbedSpec } from "./App";

export type LiveFrame = Pick<
  CampaignSnapshot,
  | "focused_hypothesis_ids"
  | "pause"
  | "campaign"
  | "hypotheses"
  | "integration_results"
  | "evidence"
  | "claim_updates"
  | "question_state"
  | "runtime_events"
  | "interpretation_events"
  | "llm_calls"
>;

// A POST can finish normally, fail before streaming starts, or return an error
// after emitting updates. A broken stream must never cause an automatic re-run.
export async function readCampaign(
  res: Response,
  update: (frame: LiveFrame) => void,
) {
  if (!res.headers.get("content-type")?.includes("application/x-ndjson")) {
    const body = await res.text();
    let result: { error?: string; campaign_id?: string };
    try {
      result = JSON.parse(body);
    } catch {
      const reply = /^\s*</.test(body) ? "an HTML page" : "an invalid response";
      throw new Error(
        `Campaign endpoint returned ${reply} (HTTP ${res.status}) instead of JSON. Check the server logs and whether a campaign already exists before retrying.`,
      );
    }
    if (!res.ok)
      throw new Error(
        result.error || `Campaign request failed (HTTP ${res.status}).`,
      );
    if (!result.campaign_id)
      throw new Error(
        "The server returned no campaign ID. Check the campaign history before retrying.",
      );
    return result.campaign_id;
  }
  if (!res.body) throw new Error("No response stream.");
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += value;
      const lines = buffer.split("\n");
      buffer = lines.pop()!;
      for (const line of lines) {
        if (!line.trim()) continue;
        const frame = JSON.parse(line);
        if (frame.progress) update(frame.progress);
        else if (frame.status >= 400)
          throw new Error(frame.data.error || "Campaign request failed.");
        else if (frame.data?.campaign_id)
          return frame.data.campaign_id as string;
      }
    }
    throw new Error(
      "Connection interrupted. Check the campaign before repeating an experiment.",
    );
  } finally {
    reader.releaseLock();
  }
}

const words = (s: string) => s.replaceAll("_", " ");
const clock = (s: string) =>
  new Date(s).toLocaleTimeString([], { hour12: false });
const names: Record<string, string> = {
  simulator: "Synthetic Ni–Fe",
  manual_upload: "Manual input",
  historical_replay: "Historical replay",
  hypothesis_generation: "Hypotheses",
  adversarial_critic: "Critique",
  prediction_matrix: "Predictions",
  sequential_refinement: "Revision",
  reprediction_modified: "Re-prediction",
  o2_rate_geom_nmol_s_cm2: "O₂ evolution",
  raw_current_mA_cm2: "Anodic current",
  faradaic_efficiency: "Faradaic efficiency",
  ecsa_ratio: "Surface area ratio",
  surface_fe_fraction: "Surface Fe fraction",
  electrolyte_fe_uM: "Dissolved Fe",
  o2_rate_ecsa_norm_nmol_s_cm2: "Area-normalized O₂",
  overpotential_margin_V: "Potential margin",
};

function Timer({ start }: { start: number }) {
  const [now, tick] = useState(Date.now);
  useEffect(() => {
    const id = setInterval(() => tick(Date.now()), 1000);
    return () => clearInterval(id);
  }, []);
  const seconds = Math.max(0, Math.floor((now - start) / 1000));
  return (
    <time>
      {Math.floor(seconds / 60)}:{String(seconds % 60).padStart(2, "0")} elapsed
    </time>
  );
}

export function Dashboard({
  data,
  runningSince,
  pending,
  testbed,
  children,
  failed,
}: {
  data: LiveFrame;
  runningSince?: number;
  pending?: CampaignSnapshot["pending_interrupt"];
  testbed?: TestbedSpec;
  children?: ReactNode;
  failed?: boolean;
}) {
  const {
    campaign: c,
    hypotheses,
    runtime_events: events,
    llm_calls: calls,
    evidence,
    integration_results: results,
    claim_updates: claimUpdates = [],
    question_state: questionState,
  } = data;
  const event = events.at(-1);
  const running = Boolean(runningSince);
  const waiting = pending?.type === "experiment_approval";
  const label = failed
    ? "Operation interrupted"
    : running
      ? event?.event_type === "step_started"
        ? event.message
        : "Updating campaign"
      : data.pause
        ? "Waiting for Gemini"
        : waiting
        ? "Awaiting your approval"
        : pending
          ? "Awaiting a measurement"
          : words(c.status);
  const scores = pending?.scores ?? [];
  const maxScore = Math.max(0.0001, ...scores.map((s) => s.composite_score));
  const revision = data.interpretation_events.at(-1);
  const observed = evidence.at(-1);
  const comparisons = results.filter(
    (r) => r.evidence_id === observed?.evidence_id,
  );
  const timeline = events
    .filter((e) => e.event_type !== "step_started")
    .reverse();
  const titles = new Map(
    testbed?.baseline_protocols.map((p) => [p.protocol_id, p.title]),
  );
  const activity = (e: LiveFrame["runtime_events"][number]) => {
    if (e.event_type === "hypotheses_revised")
      return "Hypotheses updated after evidence review";
    if (e.event_type === "retrieved")
      return e.message
        .replace(
          /^Cycle [0-9]+: retrieved /,
          "Relevant observations retrieved · ",
        )
        .replace(" relevant observation(s).", "");
    if (e.event_type === "hypotheses_generated")
      return e.message.replace("Dynamically generated", "Generated");
    if (e.event_type === "experiment_proposed")
      return e.message.replace(
        /Proposed (\S+)/,
        (_, id) => "Proposed " + (titles.get(id) || id),
      );
    if (e.event_type === "approved") return "Experiment approved by operator";
    return e.message;
  };
  const cycle = Math.min(event?.cycle_number || 1, c.max_cycles);
  const logged = calls.filter((v) => v.status === "ok").length;
  const tokens = calls.reduce(
    (n, x) => n + (x.total_tokens ?? ((x.input_tokens || 0) + (x.output_tokens || 0) + (x.thought_tokens || 0))),
    0,
  );
  const thoughts=calls.reduce((sum,x)=>sum+(x.thought_tokens??0),0);
  return (
    <section className="monitor">
      <div
        className={
          "signal " +
          (running ? "running" : failed ? "failed" : pending || data.pause ? "waiting" : "")
        }
      >
        <div>
          <span className="beacon" />
          <strong role="status">{label}</strong>
        </div>
        {runningSince ? (
          <Timer start={runningSince} />
        ) : pending && children ? (
          <a className="review-link" href="#next-action">
            {waiting ? "Review experiment" : "Enter measurement"} ↓
          </a>
        ) : (
          <span>{names[c.provider_type] || words(c.provider_type)}</span>
        )}
      </div>
      <div className="readouts">
        {[
          ["Cycle", cycle + " / " + c.max_cycles],
          ["Hypotheses", hypotheses.length],
          ["Observations", evidence.length],
          ["Gemini calls", calls.length],
          [
            "Cost left",
            +c.remaining_cost_budget.toFixed(2) + " / " + c.total_cost_budget,
          ],
          [
            "Hours left",
            +c.remaining_time_budget_hr.toFixed(2) +
              " / " +
              c.total_time_budget_hr,
          ],
        ].map(([k, v]) => (
          <div key={k}>
            <small>{k}</small>
            <strong>{v}</strong>
          </div>
        ))}
      </div>
      {(c.resolution_summary || questionState?.bounded_conclusion) && (
        <div
          className={
            c.status === "resolved"
              ? "banner banner-success"
              : "banner banner-warn"
          }
        >
          <strong>Deterministic investigation status</strong>
          <div>{questionState?.bounded_conclusion || c.resolution_summary}</div>
          {questionState && (
            <small>
              Post-transfer O₂ comparison:{" "}
              {questionState.post_transfer_o2_resolved ? "measured" : "unresolved"} ·{" "}
              {questionState.active_claim_ids.length} active ·{" "}
              {questionState.unresolved_claim_ids.length} unresolved ·{" "}
              {questionState.rejected_claim_ids.length} scoped rejection(s)
            </small>
          )}
          {questionState && questionState.discrepancies_flagged.length > 0 && (
            <ul>
              {questionState.discrepancies_flagged.map((d) => (
                <li key={d.evidence_id}>{d.summary}</li>
              ))}
            </ul>
          )}
        </div>
      )}
      {running && timeline[0] && (
        <p className="recent-event" role="log">
          Latest event: {activity(timeline[0])}
        </p>
      )}
      <div className="investigation">
        {observed && (
          <article className="panel">
            <header>
              <h2>Latest observation</h2>
              <small>
                {words(observed.origin_type)} · Run {observed.run_order}
              </small>
            </header>
            <strong>
              {names[observed.observable_name] ||
                words(observed.observable_name)}
            </strong>
            <div className="reading">
              {observed.below_lod
                ? observed.detection_limit == null
                  ? "Below detection"
                  : "< " + observed.detection_limit
                : observed.observable_value == null
                  ? "Missing"
                  : observed.observable_value +
                    (observed.uncertainty == null
                      ? ""
                      : " ± " + observed.uncertainty)}{" "}
              <small>{observed.observable_unit}</small>
            </div>
            <small>
              Reference {observed.baseline_value ?? "unknown"}
              {observed.control_passed != null &&
                (observed.control_passed
                  ? " · Control passed"
                  : " · Control failed")}
            </small>
            {observed.quality_flags.length > 0 && (
              <p className="caution">
                {observed.quality_flags.map(words).join(" · ")}
              </p>
            )}
            {comparisons.length > 0 && (
              <div className="comparisons">
                <div>
                  <small>Claim</small>
                  <small>Predicted</small>
                  <small>Observed</small>
                  <small>Verdict</small>
                </div>
                {comparisons.map((r) => (
                  <details key={r.integration_id}>
                    <summary>
                      <b>{r.hypothesis_id}</b>
                      <span>{words(r.predicted_outcome)}</span>
                      <span>{words(r.observed_outcome)}</span>
                      <strong className={r.verdict}>{r.forecast_result ?? r.verdict}</strong>
                    </summary>
                    <p>{r.explanation}</p>
                    {r.reason_codes && r.reason_codes.length > 0 && (
                      <small>
                        Role: {words(r.endpoint_role ?? "other")} · Controls: {words(r.control_status ?? "unknown")} · Codes: {r.reason_codes.join(", ")}
                      </small>
                    )}
                  </details>
                ))}
              </div>
            )}
            {revision &&
              revision.cycle_number === comparisons[0]?.cycle_number + 1 && (
                <>
                  <h3>Model conjecture (LLM — no decision authority)</h3>
                  <p>{revision.summary}</p>
                  {revision.abstention_recommended && (
                    <p className="caution">{revision.abstention_reason}</p>
                  )}
                  {revision.unresolved_uncertainties.map((u, i) => (
                    <p key={i}>Open question · {u}</p>
                  ))}
                </>
              )}
          </article>
        )}
        <article className="panel">
          <header>
            <h2>Competing hypotheses</h2>
            <small>
              {hypotheses.filter((h) => h.status !== "falsified").length} still
              under consideration
            </small>
          </header>
          {!hypotheses.length && (
            <p className="mute">
              Hypotheses will appear after the first validated response.
            </p>
          )}
          {hypotheses.map((h) => {
            const prediction = pending?.frozen_predictions?.find(
              (f) => f.hypothesis_id === h.hypothesis_id,
            );
            const claimUpdate = claimUpdates.find(
              (u) => u.hypothesis_id === h.hypothesis_id,
            );
            const counts = results.filter(
              (r) => r.hypothesis_id === h.hypothesis_id,
            );
            const displayStatus = claimUpdate?.status ?? h.status;
            const displayLabel = claimUpdate?.relative_support_label ?? h.relative_support_label;
            const displayCodes = claimUpdate?.reason_codes ?? h.reason_codes ?? [];
            return (
              <details key={h.hypothesis_id} className="claim">
                <summary>
                  <div className="claim-title">
                    <strong>
                      {h.hypothesis_id} · v{h.version}
                    </strong>
                    <small>
                      {words(displayStatus)} · {words(displayLabel)}
                      {displayStatus !== "falsified" && !!data.focused_hypothesis_ids?.length && !data.focused_hypothesis_ids.includes(h.hypothesis_id) && " · Not assessed this decision"}
                    </small>
                  </div>
                  <div>{h.statement}</div>
                  {counts.length > 0 && (
                    <div className="counts">
                      {[
                        "supported",
                        "contradicted",
                        "inconclusive",
                        "incompatible",
                      ].map((k) => {
                        const n = counts.filter((r) => r.verdict === k).length;
                        return n ? (
                          <span key={k} className={k}>
                            {n} {k}
                          </span>
                        ) : null;
                      })}
                    </div>
                  )}
                </summary>
                <p>{claimUpdate?.deterministic_summary ?? h.rationale}</p>
                {displayCodes.length > 0 && (
                  <small>Reason codes: {displayCodes.join(", ")}</small>
                )}
                {h.llm_conjecture_note && (
                  <p>
                    <strong>Additional model conjecture (unverified):</strong>{" "}
                    {h.llm_conjecture_note}
                  </p>
                )}
                {h.falsifiers?.length > 0 && (
                  <>
                    <strong>Proposed falsifiers (LLM conjecture; not independently validated)</strong>
                    <ul>
                      {h.falsifiers.map((f, i) => (
                        <li key={i}>{f}</li>
                      ))}
                    </ul>
                  </>
                )}
                {prediction && <p>{prediction.reasoning}</p>}
                <small>Origin · {words(h.origin)}</small>
              </details>
            );
          })}
        </article>
        {children}
        {scores.length > 0 && (
          <details className="expander ranking">
            <summary>Compare candidate experiments ({scores.length})</summary>
            {pending?.request.prediction_version &&
            pending.request.prediction_version > 1 ? (
              <p>Original ranking before your modification.</p>
            ) : null}
            {scores.map((s) => (
              <details className="rank" key={s.protocol_id}>
                <summary>
                  <span>
                    {s.protocol_id === pending?.request.protocol_id &&
                      pending.request.prediction_version === 1 && (
                        <strong className="supported">Selected · </strong>
                      )}
                    {titles.get(s.protocol_id) || s.protocol_id}
                  </span>
                  <b>
                    {s.feasible ? s.composite_score.toFixed(2) : "Excluded"}
                  </b>
                  <span className="track">
                    <span
                      style={{
                        width:
                          Math.max(0, (100 * s.composite_score) / maxScore) +
                          "%",
                      }}
                    />
                  </span>
                </summary>
                <small>
                  {s.expected_cost} cost · {s.expected_duration_hr} h ·{" "}
                  {s.equivalence_groups_separated} group pairs separated
                </small>
                <p>{s.justification}</p>
                {s.feasible && (
                  <>
                    <b>Predicted outcomes</b>
                    {Object.entries(s.predicted_by_hypothesis || {}).map(
                      ([id, v]) => (
                        <div className="outcome" key={id}>
                          <span>{id}</span>
                          <small>{words(v)}</small>
                        </div>
                      ),
                    )}
                  </>
                )}
              </details>
            ))}
          </details>
        )}
      </div>
      <details
        className="expander secondary-tools monitor-details"
        open={running || undefined}
      >
        <summary>Workflow history & model activity</summary>
        <h3>Workflow history ({timeline.length} events)</h3>
        <div className="trail" role="log" aria-label="Completed campaign steps">
          {timeline.length === 0 && <small>Preparing the first step…</small>}
          {timeline.map((e, i) => (
            <div key={events.length - i} className="trail-item">
              <small>
                {clock(e.timestamp_utc)} · Cycle {e.cycle_number}
              </small>
              <div>{activity(e)}</div>
            </div>
          ))}
        </div>
        <h3>Model calls ({calls.length})</h3>
        <b>{c.model_id}</b>
        <p>
          {logged} successful · {calls.length - logged} failed
          {tokens > 0 && " · " + tokens.toLocaleString() + " reported tokens"}
          {thoughts>0 && " · "+thoughts.toLocaleString()+" thought tokens"}
        </p>
        <div className="calls">
          {calls
            .slice()
            .reverse()
            .map((v, i) => (
              <div key={i}>
                <span>{names[v.role] || words(v.role)}</span>
                <small>
                  {v.status === "ok" ? "" : "Failed · "}
                  {(v.latency_ms / 1000).toFixed(1)} s
                </small>
              </div>
            ))}
        </div>
      </details>
    </section>
  );
}
