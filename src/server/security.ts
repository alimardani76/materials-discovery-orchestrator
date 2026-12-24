import crypto from "node:crypto";
import fs from "node:fs";

export class GeminiQuotaError extends Error {
  readonly statusCode = 429;
  constructor(message: string) {
    super(message);
    this.name = "GeminiQuotaError";
  }
}

export class RequestValidationError extends Error {
  readonly statusCode = 400;
  constructor(message: string) {
    super(message);
    this.name = "RequestValidationError";
  }
}

export type AuthMode = "env_passcode" | "claimed_passcode" | "setup_required";

export interface AuthTokenPayload {
  sub: string;
  jti: string;
  iat: number;
  exp: number;
}

export interface PasscodeStore {
  getAdminPasscodeHash(): string | null;
  claimAdminPasscodeHash(hash: string): boolean;
}

function sha256Buffer(text: string): Buffer {
  return crypto.createHash("sha256").update(text, "utf8").digest();
}

function base64UrlEncode(input: Buffer | string): string {
  return Buffer.from(input).toString("base64url");
}

function base64UrlDecode(input: string): string {
  return Buffer.from(input, "base64url").toString("utf8");
}

export class AuthManager {
  private readonly signingSecret: Buffer;
  private readonly store: PasscodeStore;
  private readonly envPasscodeOverride?: () => string;
  private readonly tokenTtlMs: number;
  private readonly revokedJtis = new Set<string>();
  private readonly failedAttempts = new Map<string, number[]>();

  constructor(options: {
    store: PasscodeStore;
    sessionSecret?: string;
    tokenTtlMs?: number;
    getEnvPasscode?: () => string;
  }) {
    this.store = options.store;
    const rawSecret = (options.sessionSecret ?? process.env.SESSION_SECRET ?? "").trim();
    this.signingSecret = rawSecret ? sha256Buffer(rawSecret) : crypto.randomBytes(32);
    this.tokenTtlMs = options.tokenTtlMs ?? 24 * 60 * 60 * 1000;
    this.envPasscodeOverride = options.getEnvPasscode;
  }

  private getEnvPasscode(): string {
    if (this.envPasscodeOverride) {
      return this.envPasscodeOverride().trim();
    }
    return (process.env.APP_PASSCODE ?? "").trim();
  }

  getAuthMode(): AuthMode {
    if (this.getEnvPasscode().length > 0) {
      return "env_passcode";
    }
    if (this.store.getAdminPasscodeHash() !== null) {
      return "claimed_passcode";
    }
    return "setup_required";
  }

  private checkLoginRateLimit(clientKey: string): void {
    const now = Date.now();
    const recent = (this.failedAttempts.get(clientKey) ?? []).filter((ts) => now - ts < 60_000);
    if (recent.length >= 10) {
      throw new GeminiQuotaError("Too many failed authentication attempts. Please wait 60 seconds.");
    }
    this.failedAttempts.set(clientKey, recent);
  }

  private recordFailedAttempt(clientKey: string): void {
    const now = Date.now();
    const recent = (this.failedAttempts.get(clientKey) ?? []).filter((ts) => now - ts < 60_000);
    recent.push(now);
    this.failedAttempts.set(clientKey, recent);
  }

  private clearFailedAttempts(clientKey: string): void {
    this.failedAttempts.delete(clientKey);
  }

  claimInitialPasscode(passcode: string): { token: string; auth_mode: AuthMode } {
    if (this.getAuthMode() !== "setup_required") {
      throw new Error("CONFLICT: Initial operator passcode has already been configured.");
    }
    const clean = String(passcode ?? "");
    if (clean.length < 8 || clean.length > 256) {
      throw new RequestValidationError("Passcode must be between 8 and 256 characters.");
    }
    const salt = crypto.randomBytes(16).toString("hex");
    const derived = crypto.scryptSync(clean, salt, 64).toString("hex");
    const storedHash = `${salt}:${derived}`;
    const claimed = this.store.claimAdminPasscodeHash(storedHash);
    if (!claimed) {
      throw new Error("CONFLICT: Initial operator passcode has already been configured.");
    }
    return {
      token: this.issueToken("researcher"),
      auth_mode: this.getAuthMode(),
    };
  }

  login(passcode: string, clientKey = "default"): { token: string; auth_mode: AuthMode } {
    this.checkLoginRateLimit(clientKey);
    const mode = this.getAuthMode();
    if (mode === "setup_required") {
      throw new Error("CONFLICT: Initial operator passcode setup is required before signing in.");
    }
    const candidate = String(passcode ?? "");
    let valid = false;

    if (mode === "env_passcode") {
      const expected = this.getEnvPasscode();
      valid = crypto.timingSafeEqual(sha256Buffer(candidate), sha256Buffer(expected));
    } else {
      const stored = this.store.getAdminPasscodeHash();
      if (stored && stored.includes(":")) {
        const [salt, expectedHex] = stored.split(":", 2);
        const expectedBuf = Buffer.from(expectedHex, "hex");
        const candidateBuf = crypto.scryptSync(candidate, salt, 64);
        if (expectedBuf.length === candidateBuf.length) {
          valid = crypto.timingSafeEqual(candidateBuf, expectedBuf);
        }
      }
    }

    if (!valid) {
      this.recordFailedAttempt(clientKey);
      throw new Error("UNAUTHORIZED: Invalid passcode.");
    }

    this.clearFailedAttempts(clientKey);
    return {
      token: this.issueToken("researcher"),
      auth_mode: mode,
    };
  }

  issueToken(sub = "researcher"): string {
    const now = Date.now();
    const payload: AuthTokenPayload = {
      sub,
      jti: crypto.randomUUID(),
      iat: now,
      exp: now + this.tokenTtlMs,
    };
    const encodedPayload = base64UrlEncode(JSON.stringify(payload));
    const sig = crypto.createHmac("sha256", this.signingSecret).update(encodedPayload).digest();
    return `${encodedPayload}.${base64UrlEncode(sig)}`;
  }

  verifyBearerHeader(authHeader: string | undefined): AuthTokenPayload | null {
    if (!authHeader || typeof authHeader !== "string") return null;
    const match = authHeader.match(/^Bearer\s+([A-Za-z0-9_-]+\.[A-Za-z0-9_-]+)$/);
    if (!match) return null;
    const token = match[1];
    const dotIdx = token.indexOf(".");
    if (dotIdx <= 0) return null;

    const encodedPayload = token.slice(0, dotIdx);
    const providedSigB64 = token.slice(dotIdx + 1);
    const expectedSig = crypto.createHmac("sha256", this.signingSecret).update(encodedPayload).digest();
    let providedSig: Buffer;
    try {
      providedSig = Buffer.from(providedSigB64, "base64url");
    } catch {
      return null;
    }
    if (providedSig.length !== expectedSig.length || !crypto.timingSafeEqual(providedSig, expectedSig)) {
      return null;
    }

    try {
      const parsed = JSON.parse(base64UrlDecode(encodedPayload)) as AuthTokenPayload;
      if (
        !parsed ||
        typeof parsed.sub !== "string" ||
        typeof parsed.jti !== "string" ||
        typeof parsed.exp !== "number" ||
        parsed.exp <= Date.now() ||
        this.revokedJtis.has(parsed.jti)
      ) {
        return null;
      }
      return parsed;
    } catch {
      return null;
    }
  }

  revokeBearerHeader(authHeader: string | undefined): void {
    const payload = this.verifyBearerHeader(authHeader);
    if (payload) {
      this.revokedJtis.add(payload.jti);
    }
  }
}

// A recoverable interruption is not a failed or terminated campaign.
export class GeminiBudgetError extends GeminiQuotaError {}

export class GeminiPauseError extends GeminiQuotaError {
  constructor(message: string, readonly retryAt: number, readonly autoRetry: boolean) {
    super(message);
    this.name = "GeminiPauseError";
  }
}

const pacificDate = new Intl.DateTimeFormat("en-CA", {
  timeZone: "America/Los_Angeles", year: "numeric", month: "2-digit", day: "2-digit",
});
export function pacificDay(now: number): string { return pacificDate.format(now); }
export function nextPacificDay(now: number): number {
  const day = pacificDay(now);
  // Minute resolution with a one-minute safety cushion; works on DST transitions.
  let t = Math.ceil(now / 60_000) * 60_000;
  while (pacificDay(t) === day) t += 60_000;
  return t + 60_000;
}

export const SUPPORTED_FREE_TIER_MODELS = [
  "gemini-3.5-flash-lite","gemini-3.1-flash-lite","gemini-helium","gemini-4-hydrogen",
  "gemini-3.8-flash","gemini-3.6-flash","gemini-3-flash-preview","gemini-2.5-flash-lite",
] as const;
type UsageEntry = { timestamp: number; model: string; inputTokens: number; campaignId: string | null };
function positiveEnv(name: string, fallback: number): number {
  const n = Number(process.env[name]);
  return Number.isFinite(n) && n >= 1 ? Math.floor(n) : fallback;
}
export class GeminiUsageLimiter {
  readonly maxCallsPerMinute: number;
  readonly maxCallsPerHour: number;
  readonly maxCallsPerCampaign: number;
  private readonly spacingMs: number;
  private readonly inputTokenLimit: number;
  private readonly stateFile?: string;
  private readonly now: () => number;
  private entries: UsageEntry[] = [];
  private campaignCalls = new Map<string, number>();
  private busy = false;
  private modelBlocks = new Map<string, { until: number; message: string; autoRetry: boolean }>();

  constructor(options?: {
    maxCallsPerMinute?: number;
    maxCallsPerHour?: number;
    maxCallsPerCampaign?: number;
    spacingMs?: number;
    inputTokenLimit?: number;
    stateFile?: string;
    now?: () => number;
  }) {
    // Explicit environment settings may lower, but never raise, conservative free-tier limits.
    this.maxCallsPerMinute = options?.maxCallsPerMinute ?? Math.min(3, positiveEnv("GEMINI_MAX_CALLS_PER_MINUTE", 3));
    this.maxCallsPerHour = options?.maxCallsPerHour ?? Math.min(60, positiveEnv("GEMINI_MAX_CALLS_PER_HOUR", 60));
    this.maxCallsPerCampaign = options?.maxCallsPerCampaign ?? Math.min(16, positiveEnv("GEMINI_MAX_CALLS_PER_CAMPAIGN", 16));
    this.spacingMs = options?.spacingMs ?? 20_000;
    this.inputTokenLimit = options?.inputTokenLimit ?? 50_000;
    this.now = options?.now ?? Date.now;
    this.stateFile = options?.stateFile;
    if (this.stateFile && fs.existsSync(this.stateFile)) {
      const data = JSON.parse(fs.readFileSync(this.stateFile, "utf8"));
      if (!Array.isArray(data.entries) || !Array.isArray(data.campaignCalls) || !Array.isArray(data.modelBlocks)) {
        throw new Error("Invalid Gemini quota ledger; refusing to reset local quota accounting.");
      }
      this.entries = data.entries;
      this.campaignCalls = new Map(data.campaignCalls);
      this.modelBlocks = new Map(data.modelBlocks);
      // The old classifier did not preserve proof of a daily violation. Permit
      // one manually initiated recheck for the affected Lite model after cooldown.
      // Keep all recorded usage and every other provider/local limit intact.
      const legacy = this.modelBlocks.get("gemini-3.5-flash-lite");
      if (legacy && legacy.message === "Gemini daily quota exhausted. Campaign saved; resume after provider reset." && legacy.until > this.now()) {
        this.modelBlocks.set("gemini-3.5-flash-lite", {
          until: Math.min(legacy.until, this.now()+120_000),
          message: "Previous daily-quota classification was unverified. Recheck manually after cooldown.",
          autoRetry: false,
        });
        this.persist();
      }
    }
  }

  private persist(): void {
    if (!this.stateFile) return;
    const tmp = this.stateFile + ".tmp";
    fs.writeFileSync(tmp, JSON.stringify({ entries: this.entries, campaignCalls: [...this.campaignCalls], modelBlocks: [...this.modelBlocks] }), { mode: 0o600 });
    fs.renameSync(tmp, this.stateFile);
  }
  private prune(now: number): void {
    const day = pacificDay(now);
    this.entries = this.entries.filter(e => now - e.timestamp < 3_600_000 || pacificDay(e.timestamp) === day);
    for (const [model, block] of this.modelBlocks) if (block.until <= now) this.modelBlocks.delete(model);
  }
  private dailyLimit(model: string): number {
    // Only the two verified 500/day text models receive the larger allowance.
    return /^(gemini-3\.(?:1|5)-flash-lite)$/.test(model) ? 100 : 15;
  }
  getRemainingHourlyQuota(): number {
    const now = this.now();
    this.prune(now);
    return Math.max(0, this.maxCallsPerHour - this.entries.filter(e => now-e.timestamp < 3_600_000).length);
  }
  private debit(model: string, campaignId: string | null, inputTokens: number): UsageEntry {
    const entry = { timestamp: this.now(), model, campaignId, inputTokens };
    this.entries.push(entry);
    if (campaignId) this.campaignCalls.set(campaignId, (this.campaignCalls.get(campaignId) ?? 0) + 1);
    this.persist();
    return entry;
  }
  private campaignCap(campaignId: string | null, override?: number): void {
    const cap = Math.min(this.maxCallsPerCampaign, override ?? this.maxCallsPerCampaign);
    if (campaignId && (this.campaignCalls.get(campaignId) ?? 0) >= cap)
      throw new GeminiBudgetError(`Per-campaign Gemini attempt budget (${cap}) exhausted.`);
  }
  // Backwards-compatible synchronous guard for injected/offline test clients.
  checkAndConsume(campaignId?: string | null, campaignLimitOverride?: number): void {
    const now = this.now();
    this.prune(now);
    this.campaignCap(campaignId ?? null, campaignLimitOverride);
    if (this.entries.filter(e => now-e.timestamp < 60_000).length >= this.maxCallsPerMinute)
      throw new GeminiQuotaError("Gemini per-minute limit reached.");
    if (!this.getRemainingHourlyQuota()) throw new GeminiQuotaError("Gemini hourly budget reached.");
    this.debit("offline-test", campaignId ?? null, 0);
  }
  // Reserve exactly one HTTP request. If the window is closed, return a recoverable
  // pause rather than keeping the web request open or starting another API call.
  reserve(model: string, campaignId: string | null, inputTokens: number, override?: number): {
    complete(actualInputTokens?: number | null): void;
  } {
    const now = this.now();
    this.prune(now);
    this.campaignCap(campaignId, override);
    const block = this.modelBlocks.get(model);
    if (block) throw new GeminiPauseError(block.message, block.until, block.autoRetry);
    const sameModel = this.entries.filter(e => e.model === model);
    if (sameModel.filter(e => pacificDay(e.timestamp) === pacificDay(now)).length >= this.dailyLimit(model))
      throw new GeminiPauseError("Local daily model allowance reached. Campaign saved until Pacific-time reset.", nextPacificDay(now), false);
    if (inputTokens > this.inputTokenLimit) throw new GeminiBudgetError("A single input exceeds the local token budget; reduce input size.");
    if (this.busy) throw new GeminiPauseError("Another Gemini request is in progress. Waiting for the shared request slot.", now+this.spacingMs, true);
    const hourly = this.entries.filter(e => now-e.timestamp < 3_600_000);
    const recent = sameModel.filter(e => now-e.timestamp < 60_000);
    const last = this.entries.at(-1)?.timestamp ?? -Infinity;
    let retryAt = Math.max(now, last + this.spacingMs);
    if (hourly.length >= this.maxCallsPerHour) retryAt = Math.max(retryAt, hourly[0].timestamp + 3_600_001);
    if (recent.length >= this.maxCallsPerMinute) retryAt = Math.max(retryAt, recent[0].timestamp + 60_001);
    if (recent.reduce((n,e)=>n+e.inputTokens,0)+inputTokens > this.inputTokenLimit)
      retryAt = Math.max(retryAt, recent[recent.length-1].timestamp+60_001);
    if (retryAt > now) throw new GeminiPauseError("Waiting for Gemini request/token budget.", retryAt, true);
    const entry = this.debit(model, campaignId, inputTokens);
    this.busy = true;
    let released = false;
    return { complete: (actualInputTokens) => {
      if (released) return;
      released = true;
      if (typeof actualInputTokens === "number" && Number.isFinite(actualInputTokens) && actualInputTokens >= 0)
        entry.inputTokens = actualInputTokens;
      this.busy = false;
      this.persist();
    }};
  }
  blockModel(model: string, error: GeminiPauseError): void {
    const prior = this.modelBlocks.get(model);
    if (!prior || error.retryAt >= prior.until)
      this.modelBlocks.set(model, { until: error.retryAt, message: error.message, autoRetry: error.autoRetry });
    this.persist();
  }
}
