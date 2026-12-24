import crypto from "node:crypto";
import { GoogleGenAI } from "@google/genai";
import { ScientificMemoryDB } from "./db.ts";
import {
  type CachedDocumentExtract,
  type LLMDocumentExtractionResponse,
  LLMDocumentExtractionJsonSchema,
  SchemaValidationError,
  utcNowIso,
  validateJsonSchema,
} from "./schemas.ts";
import { GeminiPauseError, GeminiUsageLimiter, RequestValidationError, SUPPORTED_FREE_TIER_MODELS, nextPacificDay } from "./security.ts";

export class MissingCredentialsError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "MissingCredentialsError";
  }
}

export function sha256Text(text: string): string {
  return crypto.createHash("sha256").update(text, "utf8").digest("hex").slice(0, 16);
}

export function fullSha256(text: string): string {
  return crypto.createHash("sha256").update(text, "utf8").digest("hex");
}

// Use the actual violated quota, not incidental mentions of "daily" in a
// provider help message. A long RetryInfo delay is not proof of a daily quota.
function errorObject(value: unknown): Record<string, unknown> | undefined {
  if (typeof value === "string") {
    try { value = JSON.parse(value); } catch { return undefined; }
  }
  if (!value || typeof value !== "object" || Array.isArray(value)) return undefined;
  const record = value as Record<string, unknown>;
  return record.error ? errorObject(record.error) ?? record : record;
}
function explicitDailyLimit(message: string): boolean {
  return /\b(?:daily|per[ -]day|rpd)\s+(?:request\s+)?(?:quota|limit)\s+(?:has been\s+)?(?:exceeded|exhausted|reached)\b/i.test(message)
    || /\b(?:quota|rate limit)\s+(?:exceeded|exhausted|reached)\b[^\n]{0,180}\blimit:\s*\d+\s+requests?\s+per[ -]day\b/i.test(message);
}
export function classifyGeminiError(err: unknown, failures: number, now = Date.now(), jitter = Math.random(), model?: string): GeminiPauseError | null {
  const obj = err as { status?: number; statusCode?: number; code?: number; message?: string; body?: unknown; error?: unknown; headers?: Headers; response?: Response };
  const provider = errorObject(obj?.error) ?? errorObject(obj?.body);
  const message = typeof provider?.message === "string" ? provider.message : obj?.message ?? String(err);
  const code = [obj?.status,obj?.statusCode,obj?.code,provider?.code,message.match(/\b(429|408|500|502|503|504|529)\b/)?.[1]].map(Number).find(n=>Number.isInteger(n)&&n>=400&&n<600)??0;
  const details = Array.isArray(provider?.details) ? provider.details.map(errorObject).filter((d): d is Record<string, unknown> => Boolean(d)) : [];
  const violations = details.flatMap(d => Array.isArray(d.violations) ? d.violations.map(errorObject).filter((v):v is Record<string, unknown>=>Boolean(v)) : []);
  // QuotaFailure.violations describes the quota actually exceeded; avoid matching
  // unrelated help text or arbitrary fields in the error response.
  const dailyViolations = violations.filter(v => /per[ _-]?day|daily|\brpd\b/i.test([v.quotaId,v.quotaMetric].filter(x=>typeof x==="string").join(" ")));
  const daily = violations.length ? dailyViolations.length>0 : explicitDailyLimit(message);
  const limited=code===429 || (code===0 && /RESOURCE_EXHAUSTED|rate limit/i.test(message));
  let seconds = 0;
  for(const detail of details) {
    const delay=String(detail.retryDelay??"").match(/^(\d+(?:\.\d+)?)s$/);
    if(delay) seconds=Math.max(seconds,Number(delay[1]));
  }
  const duration = message.match(/retry in\s*(?:(\d+)h)?\s*(?:(\d+)m)?\s*([\d.]+)s/i);
  if (duration) seconds = Math.max(seconds, Number(duration[1]||0)*3600+Number(duration[2]||0)*60+Number(duration[3]));
  const retryHeader = obj?.headers?.get?.("retry-after") ?? obj?.response?.headers?.get?.("retry-after");
  if(retryHeader) {
    const n=Number(retryHeader);
    seconds=Math.max(seconds,Number.isFinite(n)?n:Math.max(0,(Date.parse(retryHeader)-now)/1000)||0);
  }
  const requested=model ? " ("+model+")" : "";
  if (limited && daily) {
    const quotaModels = dailyViolations.map(v=>errorObject(v.quotaDimensions)?.model)
      .filter((m):m is string=>typeof m==="string" && /^[\w.-]{1,100}$/.test(m));
    const quotaModel = quotaModels.length ? " Reported quota model: "+[...new Set(quotaModels)].join(", ")+".": "";
    return new GeminiPauseError("Gemini reported a daily quota violation"+requested+"."+quotaModel+" Campaign saved; resume after provider reset.", Math.max(nextPacificDay(now),now+seconds*1000), false);
  }
  if (limited) {
    const extended=seconds>=3600;
    return new GeminiPauseError("Gemini returned a rate limit"+requested+"; daily exhaustion not confirmed. "+(extended?"Honoring the provider's extended retry delay.":"Waiting before retrying the same stage."), now+Math.max(seconds,failures===1?60:failures===2?120:240)*1000+Math.floor(jitter*5000), !extended&&failures<=2);
  }
  if ([408,500,502,503,504,529].includes(code) || /timeout|timed out|unavailable|fetch failed|network error/i.test(message)) {
    return new GeminiPauseError("Gemini temporarily unavailable. Completed stages and evidence are retained.", now+Math.max(seconds, failures===1?30:failures===2?60:120)*1000+Math.floor(jitter*5000), failures<=2);
  }
  return null;
}

export interface LLMCallMeta {
  model_id: string;
  prompt_hash: string;
  input_tokens: number | null;
  output_tokens: number | null;
  thought_tokens?: number | null;
  total_tokens?: number | null;
  latency_ms: number;
}

export interface LLMClient {
  readonly model_id: string;
  generateStructured<T>(params: {
    role: string;
    systemPrompt: string;
    userPrompt: string;
    schema: Record<string, unknown>;
    campaignId?: string | null;
    cycleNumber?: number;
  }): Promise<[T, LLMCallMeta]>;
}

const DEFAULT_MODEL = "gemini-3.5-flash-lite";

export class GeminiClient implements LLMClient {
  readonly model_id: string;
  private readonly db: ScientificMemoryDB | null;
  private readonly apiKey: string;
  private readonly failedStages = new Map<string, number>();
  private readonly invalidStages = new Set<string>();
  private readonly ai: GoogleGenAI;
  private readonly usageLimiter: GeminiUsageLimiter;
  private readonly campaignCallLimit?: number;

  constructor(options?: {
    db?: ScientificMemoryDB | null;
    modelId?: string | null;
    apiKey?: string | null;
    usageLimiter?: GeminiUsageLimiter | null;
    campaignCallLimit?: number;
    baseUrl?: string; // test transport only, never sourced from campaign input
  }) {
    this.db = options?.db ?? null;
    this.usageLimiter = options?.usageLimiter ?? new GeminiUsageLimiter();
    this.campaignCallLimit = options?.campaignCallLimit;
    this.apiKey = (options?.apiKey ?? process.env.GEMINI_API_KEY ?? "").trim();
    if (!this.apiKey) {
      throw new MissingCredentialsError(
        "GEMINI_API_KEY is not set in the server environment. Configure it in Settings > Secrets to run live Gemini reasoning."
      );
    }
    const envModel = (process.env.GEMINI_MODEL ?? "").trim();
    this.model_id = (options?.modelId || envModel || DEFAULT_MODEL).trim();
    if (!(SUPPORTED_FREE_TIER_MODELS as readonly string[]).includes(this.model_id))
      throw new RequestValidationError("Model is not configured for this free-tier discovery pilot. Use gemini-3.5-flash-lite, gemini-3.1-flash-lite or another verified text model.");

    this.ai = new GoogleGenAI({
      apiKey: this.apiKey,
      httpOptions: { headers: { "User-Agent": "aistudio-build" }, retryOptions: { attempts: 1 }, ...(options?.baseUrl ? {baseUrl:options.baseUrl}: {}) },
    });
  }

  async generateStructured<T>(params: {
    role: string;
    systemPrompt: string;
    userPrompt: string;
    schema: Record<string, unknown>;
    campaignId?: string | null;
    cycleNumber?: number;
  }): Promise<[T, LLMCallMeta]> {
    const { role, systemPrompt, userPrompt, schema, campaignId = null, cycleNumber = 0 } = params;
    const key = `${campaignId}:${cycleNumber}:${role}:${sha256Text(userPrompt)}`;
    const correcting = this.invalidStages.has(key);
    const instruction = systemPrompt + (correcting ? "\nPrevious response was malformed or incomplete. Return only complete compact JSON conforming to the exact schema." : "");
    const promptHash = sha256Text(`${role}||${instruction}||${userPrompt}`);
    // A conservative byte-based reservation avoids an extra count-tokens API request.
    // Reconcile against reported input usage after completion.
    const inputEstimate = Buffer.byteLength(instruction+"\n"+userPrompt+JSON.stringify(schema),"utf8") + 256;
    const slot = this.usageLimiter.reserve(this.model_id, campaignId, inputEstimate, this.campaignCallLimit);
    const start = performance.now();
    let inputTokens: number | null = null, outputTokens: number | null = null, thoughtTokens: number | null=null, totalTokens:number|null=null;
    try {
      const interaction = await this.ai.interactions.create({
        model: this.model_id,
        input: userPrompt,
        system_instruction: instruction,
        store: false,
        automatic_continuation: false,
        generation_config: {
          thinking_level: "low",
          max_output_tokens: role === "prediction_matrix" ? 4096 : role === "evidence_extraction" ? 4096 : 3072,
        },
        response_format: { type: "text", mime_type: "application/json", schema },
      }, { retries: { strategy: "none" }, timeout_ms: 90_000 });
      const usage = (interaction as unknown as { usage?: Record<string, unknown> }).usage;
      inputTokens = typeof usage?.total_input_tokens === "number" ? usage.total_input_tokens : typeof usage?.input_tokens === "number" ? usage.input_tokens : null;
      outputTokens = typeof usage?.total_output_tokens === "number" ? usage.total_output_tokens : typeof usage?.output_tokens === "number" ? usage.output_tokens : null;
      thoughtTokens=typeof usage?.total_thought_tokens==="number"?usage.total_thought_tokens:null;
      totalTokens=typeof usage?.total_tokens==="number"?usage.total_tokens:null;
      if (interaction.status !== "completed") throw new SchemaValidationError("Incomplete structured interaction.");
      const raw = interaction.output_text?.trim();
      if (!raw) throw new SchemaValidationError("Empty structured interaction.");
      const parsed = JSON.parse(raw) as T;
      validateJsonSchema(parsed, schema);
      const meta = { model_id: this.model_id, prompt_hash: promptHash, input_tokens: inputTokens, output_tokens: outputTokens, thought_tokens:thoughtTokens,total_tokens:totalTokens,latency_ms: performance.now()-start };
      this.db?.logLlmCall({campaign_id: campaignId, cycle_number: cycleNumber, role, ...meta, status:"ok"});
      this.failedStages.delete(key);
      this.invalidStages.delete(key);
      return [parsed, meta];
    } catch (err) {
      this.db?.logLlmCall({
        campaign_id: campaignId, cycle_number: cycleNumber, role, model_id:this.model_id, prompt_hash:promptHash,
        input_tokens:inputTokens, output_tokens:outputTokens, thought_tokens:thoughtTokens,total_tokens:totalTokens,latency_ms:performance.now()-start, status:"error",
        error_message: err instanceof Error ? err.message : String(err),
      });
      if (err instanceof SchemaValidationError || err instanceof SyntaxError) {
        this.invalidStages.add(key);
        throw new GeminiPauseError(correcting ? "Structured response remains invalid. Review or retry this stage manually." : "Invalid structured response. Retrying once with compact JSON instructions.", Date.now()+20_000, !correcting);
      }
      const failureCount = (this.failedStages.get(key)??0)+1;
      this.failedStages.set(key,failureCount);
      const pause = classifyGeminiError(err,failureCount,Date.now(),Math.random(),this.model_id);
      if (pause) {
        this.usageLimiter.blockModel(this.model_id,pause);
        throw pause;
      }
      throw err;
    } finally {
      slot.complete(inputTokens);
    }
  }

}

export const EXTRACTION_SYSTEM_PROMPT =
  "You are a scientific evidence extractor. Extract ONLY facts explicitly stated in the provided text. " +
  "Preserve exact conditions, observables, units, uncertainties, limitations, and negative/failed results. " +
  "Never invent DFT values, experimental numbers, or citations. If a detail is absent, state 'not reported'.";

export async function extractDocumentCached(input: {
  llm: LLMClient;
  db: ScientificMemoryDB;
  sourceLocator: string;
  text: string;
  campaignId?: string | null;
}): Promise<CachedDocumentExtract> {
  const { llm, db, sourceLocator, text, campaignId = null } = input;
  const docHash = fullSha256(text);
  const promptHash = sha256Text(EXTRACTION_SYSTEM_PROMPT);
  const cached = db.getCachedExtraction(docHash, llm.model_id, promptHash);
  if (cached) {
    return cached;
  }

  const userPrompt =
    `Source locator: ${sourceLocator}\n\n` +
    `Extract structured observations and limitations from the text below:\n---\n${text}\n---`;

  const [dto] = await llm.generateStructured<LLMDocumentExtractionResponse>({
    role: "evidence_extraction",
    systemPrompt: EXTRACTION_SYSTEM_PROMPT,
    userPrompt,
    schema: LLMDocumentExtractionJsonSchema,
    campaignId,
    cycleNumber: 0,
  });
  validateJsonSchema(dto, LLMDocumentExtractionJsonSchema);

  const claims = dto.claims ?? [];
  const warnings = dto.missing_metadata_warnings ?? [];

  const extract: CachedDocumentExtract = {
    doc_sha256: docHash,
    source_locator: sourceLocator,
    model_id: llm.model_id,
    prompt_hash: promptHash,
    extracted_claims: claims.map((c) => ({ ...c })),
    units_and_conditions: Array.from(
      new Set(claims.map((c) => `${c.observable_and_units} | ${c.conditions}`))
    ).sort(),
    uncertainties: Array.from(new Set(claims.map((c) => c.uncertainty).filter(Boolean))).sort(),
    limitations: Array.from(
      new Set([...claims.map((c) => c.limitation).filter(Boolean), ...warnings])
    ).sort(),
    extracted_at_utc: utcNowIso(),
  };

  db.saveCachedExtraction(extract);
  return extract;
}
