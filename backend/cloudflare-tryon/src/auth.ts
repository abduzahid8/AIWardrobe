import { hmacMessage, verifyHmac } from './crypto';

export type WorkerSecrets = Pick<Env, 'API_PROXY_SHARED_SECRET' | 'MODAL_SHARED_SECRET'>;

export class AuthError extends Error {
  constructor(
    message: string,
    readonly statusCode: number,
    readonly code: string
  ) {
    super(message);
  }
}

export interface AuthenticatedUser {
  id: string;
}

export async function verifyApiProxy(
  request: Request,
  rawBody: Uint8Array,
  env: Env & WorkerSecrets
): Promise<void> {
  const timestamp = request.headers.get('x-api-timestamp') || '';
  const nonce = request.headers.get('x-api-nonce') || '';
  const signature = request.headers.get('x-api-signature') || '';
  const now = Math.floor(Date.now() / 1000);
  if (
    !env.API_PROXY_SHARED_SECRET ||
    !/^\d{10}$/.test(timestamp) ||
    Math.abs(now - Number(timestamp)) > 300 ||
    !/^[a-f0-9-]{36}$/i.test(nonce)
  ) {
    throw new AuthError('Invalid API proxy authentication', 401, 'API_PROXY_UNAUTHORIZED');
  }
  const valid = await verifyHmac(
    env.API_PROXY_SHARED_SECRET,
    hmacMessage(timestamp, nonce, rawBody),
    signature
  );
  if (!valid) throw new AuthError('Invalid API proxy authentication', 401, 'API_PROXY_UNAUTHORIZED');
  try {
    const result = await env.DB.prepare(
      'INSERT INTO proxy_nonces(nonce, expires_at) VALUES (?, ?) ON CONFLICT(nonce) DO NOTHING'
    )
      .bind(nonce, Number(timestamp) + 300)
      .run();
    if (result.meta.changes !== 1) {
      throw new AuthError('API proxy nonce was already used', 401, 'API_PROXY_REPLAY');
    }
    if (nonce[0] === '0')
      await env.DB.prepare('DELETE FROM proxy_nonces WHERE expires_at < ?').bind(now).run();
  } catch (error) {
    if (error instanceof AuthError) throw error;
    throw new AuthError('API proxy replay protection is unavailable', 503, 'AUTH_BACKEND_UNAVAILABLE');
  }
}

export async function authenticateSupabase(
  request: Request,
  env: Env,
  fetcher: typeof fetch = fetch
): Promise<AuthenticatedUser> {
  const authorization = request.headers.get('authorization') || '';
  if (!/^Bearer\s+\S+$/i.test(authorization)) {
    throw new AuthError('Supabase bearer token is required', 401, 'UNAUTHORIZED');
  }
  if (!env.SUPABASE_URL || !env.SUPABASE_ANON_KEY) {
    throw new AuthError('Supabase authentication is not configured', 503, 'AUTH_BACKEND_UNAVAILABLE');
  }
  let response: Response;
  try {
    response = await fetcher(new URL('/auth/v1/user', env.SUPABASE_URL), {
      redirect: 'manual',
      signal: AbortSignal.timeout(10000),
      headers: {
        apikey: env.SUPABASE_ANON_KEY,
        authorization,
      },
    });
  } catch {
    throw new AuthError('Supabase authentication is unavailable', 503, 'AUTH_BACKEND_UNAVAILABLE');
  }
  if (response.status === 401 || response.status === 403) {
    throw new AuthError('Supabase bearer token is invalid', 401, 'UNAUTHORIZED');
  }
  if (!response.ok)
    throw new AuthError('Supabase authentication is unavailable', 503, 'AUTH_BACKEND_UNAVAILABLE');
  const user = (await response.json()) as { id?: unknown };
  if (typeof user.id !== 'string' || !/^[0-9a-f-]{36}$/i.test(user.id)) {
    throw new AuthError('Supabase user identity is invalid', 401, 'UNAUTHORIZED');
  }
  return { id: user.id };
}

export async function requirePremiumEntitlement(
  request: Request,
  env: Env,
  fetcher: typeof fetch = fetch
): Promise<void> {
  const authorization = request.headers.get('authorization') || '';
  if (!/^Bearer\s+\S+$/i.test(authorization))
    throw new AuthError('Supabase bearer token is required', 401, 'UNAUTHORIZED');
  const url = new URL('/rest/v1/rpc/get_subscription_status', env.SUPABASE_URL);
  let response: Response;
  try {
    response = await fetcher(url, {
      redirect: 'manual',
      signal: AbortSignal.timeout(10000),
      method: 'POST',
      headers: {
        apikey: env.SUPABASE_ANON_KEY,
        authorization,
        'content-type': 'application/json',
      },
      body: '{}',
    });
  } catch {
    throw new AuthError('Subscription status is unavailable', 503, 'SUBSCRIPTION_CHECK_UNAVAILABLE');
  }
  if (response.status === 401) throw new AuthError('Invalid bearer token', 401, 'UNAUTHORIZED');
  if (!response.ok) {
    throw new AuthError('Subscription status is unavailable', 503, 'SUBSCRIPTION_CHECK_UNAVAILABLE');
  }
  const data = (await response.json()) as
    { tier?: unknown; trial_started_at?: unknown } | Array<{ tier?: unknown; trial_started_at?: unknown }>;
  const status = Array.isArray(data) ? data[0] : data;
  const tier = status?.tier;
  if (tier === 'premium' || tier === 'vip') return;
  const trialStart = typeof status?.trial_started_at === 'string' ? Date.parse(status.trial_started_at) : NaN;
  const now = Date.now();
  if (
    tier === 'free' &&
    Number.isFinite(trialStart) &&
    trialStart <= now &&
    now - trialStart < 7 * 86400000
  ) {
    return;
  }
  throw new AuthError(
    'This feature requires a premium subscription or active trial',
    403,
    'UPGRADE_REQUIRED'
  );
}
