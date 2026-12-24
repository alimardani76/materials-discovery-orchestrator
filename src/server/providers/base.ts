import type { BlindExecutionCommand, EvidenceRecord, ProviderType } from "../schemas.ts";

const FORBIDDEN_KEY_SUBSTRINGS = [
  "hypothes",
  "predict",
  "rank",
  "expected_outcome",
  "verdict",
  "scenario",
  "ground_truth",
  "support_count",
  "contradiction_count",
  "approval_note",
  "justification",
];

export class ManualEvidencePendingError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ManualEvidencePendingError";
  }
}

function scanNested(obj: unknown, path = "root"): void {
  if (Array.isArray(obj)) {
    for (let idx = 0; idx < obj.length; idx += 1) {
      scanNested(obj[idx], `${path}[${idx}]`);
    }
    return;
  }
  if (obj !== null && typeof obj === "object") {
    for (const [k, v] of Object.entries(obj as Record<string, unknown>)) {
      const kl = String(k).toLowerCase();
      for (const token of FORBIDDEN_KEY_SUBSTRINGS) {
        if (kl.includes(token)) {
          throw new Error(`Blinding violation: forbidden key '${k}' found at ${path}.${k}`);
        }
      }
      scanNested(v, `${path}.${k}`);
    }
    return;
  }
  if (typeof obj === "string") {
    const low = obj.toLowerCase();
    for (const token of ["expected_outcome:", "predicted_outcome:", "hypothesis_id:", "ground_truth:"]) {
      if (low.includes(token)) {
        throw new Error(`Blinding violation: forbidden leakage marker '${token}' in value at ${path}`);
      }
    }
  }
}

export function validateBlindCommand(command: BlindExecutionCommand): void {
  if (!command || typeof command !== "object" || command.__brand !== "BlindExecutionCommand") {
    throw new TypeError(
      "Blinding violation: provider requires BlindExecutionCommand. Project ExperimentRequest via engine.toBlindCommand(req) first."
    );
  }
  scanNested(command.intervention_params, "intervention_params");
  scanNested(command.controls_required, "controls_required");
  scanNested(command.stop_conditions, "stop_conditions");
}

export interface EvidenceProvider {
  readonly providerType: ProviderType;
  execute(command: BlindExecutionCommand): EvidenceRecord;
  hasDataFor?(command: BlindExecutionCommand): boolean;
}

export class ExternalAPIProvider implements EvidenceProvider {
  readonly providerType: ProviderType = "external_api";
  readonly endpointUrl: string | null;
  readonly timeoutS: number;

  constructor(endpointUrl: string | null = null, timeoutS = 60.0) {
    this.endpointUrl = endpointUrl;
    this.timeoutS = timeoutS;
  }

  execute(command: BlindExecutionCommand): EvidenceRecord {
    validateBlindCommand(command);
    throw new Error(
      `ExternalAPIProvider is an integration contract only. Configure an active instrument/API endpoint (current=${String(this.endpointUrl)}).`
    );
  }
}
