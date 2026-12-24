import {
  type BlindExecutionCommand,
  type EvidenceRecord,
  type OriginType,
  type ProviderType,
  createEvidenceRecord,
  newId,
} from "../schemas.ts";
import { type EvidenceProvider, ManualEvidencePendingError, validateBlindCommand } from "./base.ts";

function optFloat(val: unknown): number | null {
  if (val === null || val === undefined || val === "") return null;
  const s = String(val).trim().toLowerCase();
  if (s === "none" || s === "nan" || s === "null" || s === "missing") return null;
  const n = Number(val);
  return Number.isNaN(n) ? null : n;
}

function optBool(val: unknown): boolean | null {
  if (val === null || val === undefined || val === "") return null;
  if (typeof val === "boolean") return val;
  const s = String(val).trim().toLowerCase();
  if (s === "true" || s === "1" || s === "yes" || s === "pass" || s === "passed") return true;
  if (s === "false" || s === "0" || s === "no" || s === "fail" || s === "failed") return false;
  return null;
}

function parseCsvRows(content: string): Array<Record<string, unknown>> {
  const rows: string[][] = [];
  let row: string[] = [];
  let field = "";
  let inQuotes = false;

  for (let i = 0; i < content.length; i += 1) {
    const ch = content[i];
    if (inQuotes) {
      if (ch === '"') {
        if (content[i + 1] === '"') {
          field += '"';
          i += 1;
        } else {
          inQuotes = false;
        }
      } else {
        field += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      row.push(field);
      field = "";
    } else if (ch === "\n") {
      row.push(field);
      rows.push(row);
      row = [];
      field = "";
    } else if (ch === "\r") {
      if (content[i + 1] === "\n") i += 1;
      row.push(field);
      rows.push(row);
      row = [];
      field = "";
    } else {
      field += ch;
    }
  }
  if (field.length > 0 || row.length > 0) {
    row.push(field);
    rows.push(row);
  }
  if (rows.length < 2) return [];
  const headers = rows[0].map((h) => h.trim());
  const out: Array<Record<string, unknown>> = [];
  for (let r = 1; r < rows.length; r += 1) {
    const vals = rows[r];
    if (vals.length === 1 && vals[0].trim() === "") continue;
    const obj: Record<string, unknown> = {};
    for (let c = 0; c < headers.length; c += 1) {
      obj[headers[c]] = vals[c] ?? "";
    }
    out.push(obj);
  }
  return out;
}

export function parseEvidenceCsvOrJson(content: string, fmt = "json"): Array<Record<string, unknown>> {
  const fmtL = fmt.trim().toLowerCase();
  if (fmtL === "json") {
    const data = JSON.parse(content);
    if (Array.isArray(data)) {
      return data.map((item) => ({ ...(item as Record<string, unknown>) }));
    }
    if (data && typeof data === "object") {
      return [{ ...(data as Record<string, unknown>) }];
    }
    throw new Error("JSON evidence must be an object or array of objects.");
  }
  if (fmtL === "csv") {
    return parseCsvRows(content);
  }
  throw new Error(`Unsupported evidence format: ${fmt}`);
}

function extractDict(val: unknown): Record<string, unknown> {
  if (val && typeof val === "object" && !Array.isArray(val)) {
    return { ...(val as Record<string, unknown>) };
  }
  if (typeof val === "string" && val.trim()) {
    const parsed = JSON.parse(val);
    if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
      return { ...(parsed as Record<string, unknown>) };
    }
  }
  return {};
}

function valuesMatch(a: unknown, b: unknown): boolean {
  if (typeof a === "number" && typeof b === "number") {
    return Math.abs(a - b) <= 1e-6 * Math.max(1.0, Math.abs(a), Math.abs(b));
  }
  return a === b;
}

function rowToEvidence(
  row: Record<string, unknown>,
  command: BlindExecutionCommand,
  options: {
    providerType: ProviderType;
    originType: OriginType;
    defaultSource: string;
  }
): EvidenceRecord {
  const obsVal = optFloat(row.observable_value);
  const uncVal = optFloat(row.uncertainty);
  const lodVal = optFloat(row.detection_limit);
  const baseVal = optFloat(row.baseline_value);

  const flagsRaw = row.quality_flags ?? [];
  const flags: string[] =
    typeof flagsRaw === "string"
      ? flagsRaw
          .split(";")
          .map((f) => f.trim())
          .filter(Boolean)
      : Array.isArray(flagsRaw)
        ? flagsRaw.map((f) => String(f))
        : [];

  const limsRaw = row.limitations ?? [];
  const limitations: string[] =
    typeof limsRaw === "string"
      ? limsRaw
          .split(";")
          .map((f) => f.trim())
          .filter(Boolean)
      : Array.isArray(limsRaw)
        ? limsRaw.map((f) => String(f))
        : [];

  if (obsVal === null && !flags.includes("missing_observation")) {
    flags.push("missing_observation");
  }

  if (uncVal === null) {
    if (!flags.includes("missing_uncertainty")) {
      flags.push("missing_uncertainty");
    }
    limitations.push(
      "Uncertainty not reported in source record; target instrument precision was NOT substituted."
    );
  }

  let belowLod = Boolean(optBool(row.below_lod) ?? false);
  if (obsVal !== null && lodVal !== null && obsVal < lodVal) {
    belowLod = true;
  }
  if (belowLod && !flags.includes("below_detection_limit")) {
    flags.push("below_detection_limit");
  }

  const ocDict = extractDict(row.operating_conditions);
  const ipDict = extractDict(row.intervention_params);
  const reportedConditions = Object.keys(ocDict).length > 0 ? ocDict : ipDict;

  const missing = Object.keys(command.intervention_params).filter(
    (key) => !(key in reportedConditions)
  );
  if (missing.length > 0 || !row.observable_name || !row.observable_unit) {
    flags.push("missing_observation_metadata");
    limitations.push(`Missing reported observable/unit or experimental conditions: ${missing.join(", ")}`);
  }

  for (const key of Object.keys(command.intervention_params)) {
    if (key in reportedConditions) {
      if (!valuesMatch(reportedConditions[key], command.intervention_params[key])) {
        if (!flags.includes("operating_condition_mismatch")) {
          flags.push("operating_condition_mismatch");
        }
        limitations.push(
          `Condition mismatch for '${key}': row=${JSON.stringify(reportedConditions[key])} vs requested=${JSON.stringify(command.intervention_params[key])}.`
        );
      }
    }
  }

  const rowProtocol = row.protocol_id;
  if (rowProtocol && String(rowProtocol) !== command.protocol_id) {
    if (!flags.includes("operating_condition_mismatch")) {
      flags.push("operating_condition_mismatch");
    }
    limitations.push(
      `Protocol mismatch: row protocol='${String(rowProtocol)}' vs requested='${command.protocol_id}'.`
    );
  }

  if (options.providerType === "manual_upload") {
    const idKeys: Array<keyof Pick<BlindExecutionCommand, "request_id" | "sample_id" | "batch_id" | "cell_id">> = [
      "request_id",
      "sample_id",
      "batch_id",
      "cell_id",
    ];
    for (const key of idKeys) {
      if (row[key] !== null && row[key] !== undefined && String(row[key]) !== String(command[key])) {
        flags.push("operating_condition_mismatch");
        limitations.push("Manual observation identity does not match its approved request.");
        break;
      }
    }
  }

  const recipe = extractDict(row.precursor_recipe);
  let state = extractDict(row.measured_state);
  if (Object.keys(state).length === 0 && obsVal !== null) {
    state = { [String(row.observable_name || command.observable_name)]: obsVal };
  }

  const parseStringList = (val: unknown): string[] =>
    typeof val === "string"
      ? val.split(";").map((s) => s.trim()).filter(Boolean)
      : Array.isArray(val)
        ? val.map((s) => String(s).trim()).filter(Boolean)
        : [];
  const verifiedChecks = parseStringList(row.verified_checks ?? row.verified_controls);
  const verifiedAssumptions = parseStringList(row.verified_assumptions);
  const depKeyRaw = row.dependency_key ?? row.raw_measurement_id ?? row.parent_evidence_id;

  return createEvidenceRecord({
    evidence_id: String(row.evidence_id || newId("ev")),
    campaign_id: command.campaign_id,
    request_id: command.request_id,
    provider_type: options.providerType,
    origin_type: options.originType,
    source_locator: String(row.source_locator || options.defaultSource),
    sample_id: String(row.sample_id || command.sample_id),
    batch_id: String(row.batch_id || command.batch_id),
    cell_id: String(row.cell_id || command.cell_id),
    run_order: Number(row.run_order || command.run_order),
    precursor_recipe: recipe,
    measured_state: state,
    operating_conditions: reportedConditions,
    observable_name: String(row.observable_name || "not_reported"),
    observable_value: obsVal,
    observable_unit: String(row.observable_unit || "not_reported"),
    non_negative_observable: command.non_negative_observable,
    is_control: command.is_control,
    is_reference_or_blank: Boolean(row.is_reference_or_blank ?? command.is_reference_or_blank),
    controls_required: [...command.controls_required],
    verified_checks: verifiedChecks,
    verified_assumptions: verifiedAssumptions,
    dependency_key: depKeyRaw ? String(depKeyRaw) : undefined,
    is_proxy_only: command.is_proxy_only,
    baseline_value: baseVal,
    uncertainty: uncVal,
    detection_limit: lodVal,
    below_lod: belowLod,
    control_passed: optBool(row.control_passed),
    actual_cost: Number(optFloat(row.actual_cost) ?? 0.0),
    actual_duration_hr: Number(optFloat(row.actual_duration_hr) ?? 0.0),
    quality_flags: flags,
    limitations: limitations.length > 0 ? limitations : ["Externally supplied record; verify calibration and raw files."],
    assumptions_note: String(row.assumptions_note || "Imported empirical/historical observation."),
    raw_metadata: { imported_protocol_id: rowProtocol || command.protocol_id },
  });
}

export class HistoricalReplayProvider implements EvidenceProvider {
  readonly providerType = "historical_replay" as const;
  private rows: Array<Record<string, unknown>>;
  private consumedIndices = new Set<number>();
  readonly sourceLabel: string;

  constructor(rows: Array<Record<string, unknown>>, sourceLabel = "historical_dataset") {
    this.rows = rows.map((r) => ({ ...r }));
    this.sourceLabel = sourceLabel;
  }

  remainingCount(): number {
    return this.rows.length - this.consumedIndices.size;
  }

  execute(command: BlindExecutionCommand): EvidenceRecord {
    validateBlindCommand(command);
    let matchIdx: number | null = null;
    for (let idx = 0; idx < this.rows.length; idx += 1) {
      if (this.consumedIndices.has(idx)) continue;
      if (String(this.rows[idx].protocol_id ?? "") === command.protocol_id) {
        matchIdx = idx;
        break;
      }
    }

    if (matchIdx === null) {
      return createEvidenceRecord({
        evidence_id: newId("ev"),
        campaign_id: command.campaign_id,
        request_id: command.request_id,
        provider_type: this.providerType,
        origin_type: "historical_replay",
        source_locator: `${this.sourceLabel}#no_matching_protocol`,
        sample_id: command.sample_id,
        batch_id: command.batch_id,
        cell_id: command.cell_id,
        run_order: command.run_order,
        operating_conditions: {},
        observable_name: command.observable_name,
        observable_value: null,
        observable_unit: command.observable_unit,
        non_negative_observable: command.non_negative_observable,
        is_control: command.is_control,
        is_proxy_only: command.is_proxy_only,
        uncertainty: null,
        quality_flags: ["missing_in_replay_dataset"],
        limitations: [
          `No unconsumed historical record matched exact protocol_id='${command.protocol_id}'. Unrelated protocols were intentionally NOT substituted.`,
        ],
      });
    }

    this.consumedIndices.add(matchIdx);
    return rowToEvidence(this.rows[matchIdx], command, {
      providerType: this.providerType,
      originType: "historical_replay",
      defaultSource: `${this.sourceLabel}#row_${matchIdx}`,
    });
  }
}

export class ManualUploadProvider implements EvidenceProvider {
  readonly providerType = "manual_upload" as const;
  private queueByRequest = new Map<string, Record<string, unknown>>();
  private queueByProtocol = new Map<string, Array<Record<string, unknown>>>();

  submitForRequest(requestId: string, row: Record<string, unknown>): void {
    this.queueByRequest.set(requestId, { ...row });
  }

  submitBulkRows(rows: Array<Record<string, unknown>>): void {
    for (const row of rows) {
      const reqId = row.request_id;
      if (reqId) {
        this.queueByRequest.set(String(reqId), { ...row });
      } else if (row.protocol_id) {
        const proto = String(row.protocol_id);
        const list = this.queueByProtocol.get(proto) ?? [];
        list.push({ ...row });
        this.queueByProtocol.set(proto, list);
      } else {
        throw new Error("Bulk manual rows must specify either 'request_id' or 'protocol_id'.");
      }
    }
  }

  hasDataFor(command: BlindExecutionCommand): boolean {
    const byProto = this.queueByProtocol.get(command.protocol_id);
    return this.queueByRequest.has(command.request_id) || Boolean(byProto && byProto.length > 0);
  }

  execute(command: BlindExecutionCommand): EvidenceRecord {
    validateBlindCommand(command);
    let row: Record<string, unknown> | undefined;
    if (this.queueByRequest.has(command.request_id)) {
      row = this.queueByRequest.get(command.request_id);
      this.queueByRequest.delete(command.request_id);
    } else {
      const list = this.queueByProtocol.get(command.protocol_id);
      if (list && list.length > 0) {
        row = list.shift();
      }
    }

    if (!row) {
      throw new ManualEvidencePendingError(
        `No manual evidence uploaded yet matching request '${command.request_id}' or protocol '${command.protocol_id}'.`
      );
    }

    return rowToEvidence(row, command, {
      providerType: this.providerType,
      originType: "manual_upload",
      defaultSource: `manual_upload://${command.request_id}`,
    });
  }
}
