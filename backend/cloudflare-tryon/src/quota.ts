export class QuotaError extends Error {
  constructor(
    message: string,
    readonly statusCode: number,
    readonly code: string
  ) {
    super(message);
  }
}

export interface ReservationInput {
  requestId: string;
  userId: string;
  usageDay: string;
  usageMonth: string;
  visibility: 'catalog' | 'private';
  cacheKey: string;
  dailyCap: number;
  monthlyCapCents: number;
  reserveCents: number;
  createdAt: number;
}

export interface ExistingRequest {
  request_id: string;
  user_id: string;
  status: 'reserved' | 'succeeded' | 'rejected' | 'uncertain';
  cache_visibility: 'catalog' | 'private';
  cache_key: string;
}

export function budgetConfiguration(env: Env): {
  monthlyCapCents: number;
  dailyCap: number;
  pricePerSecond: number;
  maxRenderSeconds: number;
  startupReserveSeconds: number;
} {
  const monthlyCapUsd = Number(env.MODAL_MONTHLY_CREDIT_CAP_USD);
  const pricePerSecond = Number(env.MODAL_ESTIMATED_USD_PER_SECOND);
  const maxRenderSeconds = Number(env.MODAL_MAX_RENDER_SECONDS);
  const startupReserveSeconds = Number(env.MODAL_STARTUP_RESERVE_SECONDS);
  const dailyCap = Number(env.TRYON_USER_DAILY_CAP);
  if (!Number.isFinite(monthlyCapUsd) || monthlyCapUsd <= 0 || monthlyCapUsd >= 30) {
    throw new QuotaError(
      'Modal monthly cap must be greater than $0 and less than $30',
      503,
      'BUDGET_CONFIG_INVALID'
    );
  }
  if (!Number.isFinite(pricePerSecond) || pricePerSecond < 0.0004) {
    throw new QuotaError(
      'Verified total Modal billable rate must be configured before inference',
      503,
      'BUDGET_CONFIG_INVALID'
    );
  }
  if (!Number.isInteger(maxRenderSeconds) || maxRenderSeconds < 1 || maxRenderSeconds > 900) {
    throw new QuotaError(
      'Modal render timeout must be between 1 and 900 seconds',
      503,
      'BUDGET_CONFIG_INVALID'
    );
  }
  if (
    !Number.isInteger(startupReserveSeconds) ||
    startupReserveSeconds < 180 ||
    startupReserveSeconds > 300
  ) {
    throw new QuotaError(
      'Modal startup reserve must be between 0 and 300 seconds',
      503,
      'BUDGET_CONFIG_INVALID'
    );
  }
  if (!Number.isInteger(dailyCap) || dailyCap < 1 || dailyCap > 12) {
    throw new QuotaError('Per-user daily render cap must be between 1 and 12', 503, 'BUDGET_CONFIG_INVALID');
  }
  return {
    monthlyCapCents: Math.floor(monthlyCapUsd * 100),
    dailyCap,
    pricePerSecond,
    maxRenderSeconds,
    startupReserveSeconds,
  };
}

export function estimateMaxRenderCents(
  maxRenderSeconds: number,
  pricePerSecond: number,
  startupReserveSeconds = 0
): number {
  return Math.max(1, Math.ceil((maxRenderSeconds + startupReserveSeconds) * pricePerSecond * 100));
}

export function actualRenderCents(
  totalMs: number,
  pricePerSecond: number,
  startupReserveSeconds = 0
): number {
  if (!Number.isFinite(totalMs) || totalMs < 0) {
    throw new QuotaError('Modal returned invalid latency telemetry', 502, 'MODAL_TELEMETRY_INVALID');
  }
  return Math.ceil((totalMs / 1000 + startupReserveSeconds) * pricePerSecond * 100);
}

export async function getRequest(db: D1Database, requestId: string): Promise<ExistingRequest | null> {
  return db
    .prepare(
      'SELECT request_id, user_id, status, cache_visibility, cache_key FROM tryon_requests WHERE request_id = ?'
    )
    .bind(requestId)
    .first<ExistingRequest>();
}

export async function reserveRender(db: D1Database, input: ReservationInput): Promise<void> {
  try {
    await db
      .prepare(
        `INSERT INTO tryon_requests
          (request_id, user_id, usage_day, usage_month, cache_visibility, cache_key,
           daily_cap, monthly_cap_cents, reserved_cents, status, created_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'reserved', ?)`
      )
      .bind(
        input.requestId,
        input.userId,
        input.usageDay,
        input.usageMonth,
        input.visibility,
        input.cacheKey,
        input.dailyCap,
        input.monthlyCapCents,
        input.reserveCents,
        input.createdAt
      )
      .run();
  } catch (error) {
    const message = error instanceof Error ? error.message : '';
    if (message.includes('daily_quota_exceeded')) {
      throw new QuotaError('Daily uncached render limit reached', 429, 'DAILY_QUOTA_EXCEEDED');
    }
    if (message.includes('monthly_modal_budget_exhausted')) {
      throw new QuotaError('Monthly Modal credit safety cap reached', 429, 'MONTHLY_BUDGET_EXCEEDED');
    }
    if (message.toLowerCase().includes('unique constraint')) {
      throw new QuotaError('Request ID has already been used', 409, 'IDEMPOTENCY_CONFLICT');
    }
    throw new QuotaError('Render quota reservation failed', 503, 'QUOTA_BACKEND_UNAVAILABLE');
  }
}

// A dispatch cannot legitimately settle after this: the Modal call deadline is
// 900s including continuation polls, plus bounded pre-dispatch loads. Rows stuck
// in 'reserved' past the TTL were orphaned by a dead invocation and are released;
// rows stuck in 'uncertain' settle at their full reserved amount (the provider
// may have billed them), which keeps budget consumption unchanged but terminal.
export const RESERVATION_TTL_SECONDS = 3600;

export async function reapExpiredReservations(
  db: D1Database,
  nowSeconds: number,
  ttlSeconds = RESERVATION_TTL_SECONDS
): Promise<{ expiredReserved: number; expiredUncertain: number }> {
  const cutoff = nowSeconds - ttlSeconds;
  const rejected = await db
    .prepare(
      "UPDATE tryon_requests SET status = 'rejected', actual_cents = 0, completed_at = ? WHERE status = 'reserved' AND created_at < ? RETURNING request_id"
    )
    .bind(nowSeconds, cutoff)
    .all<{ request_id: string }>();
  const settled = await db
    .prepare(
      "UPDATE tryon_requests SET status = 'succeeded', actual_cents = reserved_cents, completed_at = ? WHERE status = 'uncertain' AND created_at < ? RETURNING request_id"
    )
    .bind(nowSeconds, cutoff)
    .all<{ request_id: string }>();
  return { expiredReserved: rejected.results.length, expiredUncertain: settled.results.length };
}

export async function settleRender(
  db: D1Database,
  requestId: string,
  status: 'succeeded' | 'rejected' | 'uncertain',
  actualCents: number,
  completedAt: number
): Promise<void> {
  try {
    const result = await db
      .prepare(
        "UPDATE tryon_requests SET status = ?, actual_cents = ?, completed_at = ? WHERE request_id = ? AND status = 'reserved' RETURNING request_id"
      )
      .bind(status, actualCents, completedAt, requestId)
      .first<{ request_id: string }>();
    // meta.changes can also include the monthly budget trigger.
    if (result?.request_id !== requestId) {
      throw new QuotaError('Render reservation could not be settled', 503, 'QUOTA_SETTLEMENT_FAILED');
    }
  } catch (error) {
    if (error instanceof QuotaError) throw error;
    throw new QuotaError('Render reservation could not be settled', 503, 'QUOTA_SETTLEMENT_FAILED');
  }
}
