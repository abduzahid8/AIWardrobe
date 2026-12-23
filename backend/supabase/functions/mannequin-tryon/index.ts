// =============================================================================
// Mannequin Try-On Edge Proxy
// =============================================================================
// Enforces Supabase Auth + per-minute rate limit + authoritative try-on quota
// (027_authoritative_usage.sql via feature: 'try-on'), then forwards authenticated
// requests to Node. Node signs the exact normalized Worker payload once.
// Never distribute API_PROXY_SHARED_SECRET to a mobile client.
// =============================================================================

import { serve } from 'https://deno.land/std@0.168.0/http/server.ts'
import { enforceRateLimit } from '../_shared/rateLimit.ts'

const corsHeaders = {
  'Access-Control-Allow-Origin': '*',
  'Access-Control-Allow-Headers': 'authorization, x-client-info, apikey, content-type, idempotency-key',
}

const CATEGORY_BY_SLOT: Record<string, string> = {
  top: 'tops',
  layer: 'layer',
  bottom: 'bottoms',
  shoes: 'shoes',
  dress: 'one-pieces',
}

interface VerifiedAuthEntry {
  userId: string
  tier: string
  trialStartedAt: string | null
  expiresAt: number
}

const EDGE_AUTH_CACHE_TTL_MS = 60_000
const EDGE_AUTH_CACHE_MAX = 256
const edgeAuthCache = new Map<string, VerifiedAuthEntry>()

async function sha256Hex(value: string): Promise<string> {
  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(value))
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('')
}

async function resolveProxyVerifiedAuth(authHeader: string): Promise<Omit<VerifiedAuthEntry, 'expiresAt'> | undefined> {
  const supabaseUrl = (Deno.env.get('SUPABASE_URL') || Deno.env.get('SB_URL') || '').trim().replace(/\/+$/, '')
  const anonKey = (Deno.env.get('SUPABASE_ANON_KEY') || '').trim()
  if (!supabaseUrl || !anonKey || !/^Bearer\s+\S+$/i.test(authHeader)) return undefined

  const key = await sha256Hex(authHeader)
  const cached = edgeAuthCache.get(key)
  if (cached && Date.now() < cached.expiresAt) {
    edgeAuthCache.delete(key)
    edgeAuthCache.set(key, cached)
    return { userId: cached.userId, tier: cached.tier, trialStartedAt: cached.trialStartedAt }
  }

  try {
    const [userRes, subRes] = await Promise.all([
      fetch(`${supabaseUrl}/auth/v1/user`, {
        headers: { apikey: anonKey, authorization: authHeader },
        signal: AbortSignal.timeout(5000),
      }),
      fetch(`${supabaseUrl}/rest/v1/rpc/get_subscription_status`, {
        method: 'POST',
        headers: { apikey: anonKey, authorization: authHeader, 'content-type': 'application/json' },
        body: '{}',
        signal: AbortSignal.timeout(5000),
      }),
    ])
    if (!userRes.ok || !subRes.ok) return undefined
    const userJson = (await userRes.json()) as { id?: unknown }
    const subRaw = await subRes.json()
    const sub = (Array.isArray(subRaw) ? subRaw[0] : subRaw) as { tier?: unknown; trial_started_at?: unknown }
    if (typeof userJson?.id !== 'string' || typeof sub?.tier !== 'string') return undefined
    const entry: VerifiedAuthEntry = {
      userId: userJson.id,
      tier: sub.tier,
      trialStartedAt: typeof sub.trial_started_at === 'string' ? sub.trial_started_at : null,
      expiresAt: Date.now() + EDGE_AUTH_CACHE_TTL_MS,
    }
    while (edgeAuthCache.size >= EDGE_AUTH_CACHE_MAX) {
      const oldest = edgeAuthCache.keys().next().value
      if (oldest !== undefined) edgeAuthCache.delete(oldest)
      else break
    }
    edgeAuthCache.set(key, entry)
    return { userId: entry.userId, tier: entry.tier, trialStartedAt: entry.trialStartedAt }
  } catch {
    return undefined
  }
}

async function signWorkerBody(secret: string, timestamp: string, nonce: string, body: string): Promise<string> {
  const encoder = new TextEncoder()
  const key = await crypto.subtle.importKey(
    'raw',
    encoder.encode(secret),
    { name: 'HMAC', hash: 'SHA-256' },
    false,
    ['sign']
  )
  const payload = encoder.encode(`${timestamp}.${nonce}.${body}`)
  const sig = await crypto.subtle.sign('HMAC', key, payload)
  return Array.from(new Uint8Array(sig))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('')
}

function makeWorkerRenderPayload(
  body: Record<string, unknown>,
  idempotencyKey: string | null,
  proxyVerifiedAuth?: Omit<VerifiedAuthEntry, 'expiresAt'>
) {
  const mannequinSpec =
    body.mannequinSpec && typeof body.mannequinSpec === 'object'
      ? (body.mannequinSpec as Record<string, unknown>)
      : undefined
  const bucketId =
    body.mannequinBucketId ||
    mannequinSpec?.mannequinBucketId ||
    mannequinSpec?.bucketId
  const rawItems = Array.isArray(body.garments) ? (body.garments as Array<Record<string, unknown>>) : null
  const garments = rawItems
    ? rawItems
        .filter((g) => String(g.slot || '') !== 'accessory')
        .map((garment) => ({
          id: garment.id,
          ...(typeof garment.name === 'string' && garment.name.trim() ? { name: garment.name.trim() } : {}),
          category: CATEGORY_BY_SLOT[String(garment.slot || '')] || garment.category,
          source: garment.source || 'user',
          imageUrl: garment.imageUrl || garment.imageUri,
          garmentPhotoType: garment.garmentPhotoType || 'flat-lay',
        }))
    : body.garments
  return {
    requestId: body.requestId || idempotencyKey || crypto.randomUUID(),
    mannequinBucketId: bucketId,
    photoProcessingConsent: body.photoProcessingConsent === true,
    numTimesteps: body.numTimesteps ?? 4,
    ...(typeof body.angle === 'string' ? { angle: body.angle } : {}),
    ...(typeof body.fitIntent === 'string' ? { fitIntent: body.fitIntent } : {}),
    ...(typeof body.tuckPolicy === 'string' ? { tuckPolicy: body.tuckPolicy } : {}),
    ...(proxyVerifiedAuth ? { proxyVerifiedAuth } : {}),
    garments,
  }
}

let cachedWorkerConfig: { url: string; secret: string } | null = null

async function readVaultSecret(supabaseUrl: string, serviceKey: string, name: string): Promise<string> {
  const res = await fetch(`${supabaseUrl}/rest/v1/rpc/get_tryon_vault_secret`, {
    method: 'POST',
    headers: {
      apikey: serviceKey,
      Authorization: `Bearer ${serviceKey}`,
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ p_name: name }),
    signal: AbortSignal.timeout(5000),
  })
  if (!res.ok) return ''
  const value = await res.json().catch(() => null)
  return typeof value === 'string' ? value.trim() : ''
}

async function resolveDirectWorkerConfig(): Promise<{ url: string; secret: string }> {
  const envUrl = (Deno.env.get('CLOUDFLARE_TRYON_URL') || '').trim().replace(/\/+$/, '')
  const envSecret = (Deno.env.get('API_PROXY_SHARED_SECRET') || '').trim()
  if (envUrl && envSecret) return { url: envUrl, secret: envSecret }
  if (cachedWorkerConfig) return cachedWorkerConfig
  const supabaseUrl = (Deno.env.get('SUPABASE_URL') || Deno.env.get('SB_URL') || '').trim().replace(/\/+$/, '')
  const serviceKey = (Deno.env.get('SUPABASE_SERVICE_ROLE_KEY') || Deno.env.get('SB_SERVICE_KEY') || '').trim()
  if (!supabaseUrl || !serviceKey) return { url: envUrl, secret: envSecret }
  try {
    const [vaultUrl, vaultSecret] = await Promise.all([
      envUrl ? Promise.resolve(envUrl) : readVaultSecret(supabaseUrl, serviceKey, 'CLOUDFLARE_TRYON_URL'),
      envSecret ? Promise.resolve(envSecret) : readVaultSecret(supabaseUrl, serviceKey, 'API_PROXY_SHARED_SECRET'),
    ])
    const cleanUrl = vaultUrl.trim().replace(/\/+$/, '')
    const cleanSecret = vaultSecret.trim()
    if (cleanUrl && cleanSecret) {
      cachedWorkerConfig = { url: cleanUrl, secret: cleanSecret }
      return cachedWorkerConfig
    }
  } catch {
    // Fall back to RENDER_API_URL / EXPRESS_API_URL if Vault lookup fails.
  }
  return { url: envUrl, secret: envSecret }
}

serve(async (req: Request) => {
  if (req.method === 'OPTIONS') {
    return new Response('ok', { headers: corsHeaders })
  }

  const respond = (body: unknown, status = 200) =>
    new Response(JSON.stringify(body), {
      status,
      headers: { ...corsHeaders, 'Content-Type': 'application/json' },
    })

  if (req.method !== 'POST') {
    return respond({ success: false, error: 'Method not allowed' }, 405)
  }

  const { url: cloudflareTryonUrl, secret: apiProxySecret } = await resolveDirectWorkerConfig()
  const upstreamBase = (
    Deno.env.get('RENDER_API_URL') ||
    Deno.env.get('EXPRESS_API_URL') ||
    ''
  ).trim().replace(/\/+$/, '')

  let body: Record<string, unknown>
  try {
    body = await req.json()
  } catch {
    return respond({ success: false, error: 'Invalid JSON body' }, 400)
  }

  if (!body || typeof body !== 'object') {
    return respond({ success: false, error: 'Request body must be a JSON object' }, 400)
  }

  const action = typeof body.action === 'string' ? body.action.toLowerCase() : ''
  if (action && !['resolve', 'render', 'start', 'poll', 'legacy', 'derive'].includes(action)) {
    return respond({ success: false, error: 'Invalid action' }, 400)
  }

  const bucketId = typeof body.mannequinBucketId === 'string' ? body.mannequinBucketId : ''
  if (action === 'derive' || body.mode === 'personal' || bucketId.startsWith('f_') || bucketId === 'personal') {
    return respond({
      success: false,
      error: 'Personal mode, female mannequin, and body derivation have been removed',
      code: 'FEATURE_REMOVED',
    }, 410)
  }

  const isStart = action === 'start'
  const isPoll = action === 'poll'
  const readOnly = action === 'resolve'

  const useDirectWorker =
    Boolean(cloudflareTryonUrl && apiProxySecret) &&
    (readOnly || isStart || isPoll || action === 'render' || action === '')

  if (!useDirectWorker && (isStart || isPoll)) {
    return respond({ success: false, error: 'Invalid action' }, 400)
  }

  if (!useDirectWorker && !upstreamBase) {
    return respond({
      success: false,
      error: 'Mannequin try-on backend is not configured',
    }, 503)
  }

  if (isPoll && (typeof body.jobToken !== 'string' || !body.jobToken.trim())) {
    return respond({ success: false, error: 'Invalid jobToken' }, 400)
  }

  const rateLimitConfig = readOnly
    ? { feature: 'mannequin-resolve', limit: 60 }
    : isPoll
      ? { feature: 'mannequin-poll', limit: 60 }
      : { feature: 'try-on', limit: 10 }
  const denied = await enforceRateLimit(req, {
    ...rateLimitConfig,
    meterPaidWork: false,
    headers: corsHeaders,
  })
  if (denied) return denied

  const authHeader = req.headers.get('authorization') || ''
  if (useDirectWorker) {
    const workerPath = readOnly
      ? '/v1/mannequin/resolve'
      : isStart
        ? '/v1/tryon/jobs'
        : isPoll
          ? '/v1/tryon/jobs/poll'
          : '/v1/tryon/render'
    const proxyVerifiedAuth = readOnly ? undefined : await resolveProxyVerifiedAuth(authHeader)
    const workerPayload = readOnly
      ? { mannequinBucketId: body.mannequinBucketId }
      : isPoll
        ? {
            jobToken: String(body.jobToken).trim(),
            ...(proxyVerifiedAuth ? { proxyVerifiedAuth } : {}),
          }
        : makeWorkerRenderPayload(body, req.headers.get('idempotency-key'), proxyVerifiedAuth)
    const bodyText = JSON.stringify(workerPayload)
    const timestamp = String(Math.floor(Date.now() / 1000))
    const nonce = crypto.randomUUID()
    const signature = await signWorkerBody(apiProxySecret, timestamp, nonce, bodyText)
    const timeoutMs = readOnly ? 15000 : isStart ? 30000 : isPoll ? 20000 : 145000
    try {
      const workerRes = await fetch(`${cloudflareTryonUrl}${workerPath}`, {
        method: 'POST',
        redirect: 'error',
        headers: {
          'Content-Type': 'application/json',
          Authorization: authHeader,
          'X-API-Timestamp': timestamp,
          'X-API-Nonce': nonce,
          'X-API-Signature': signature,
        },
        body: bodyText,
        signal: AbortSignal.timeout(timeoutMs),
      })
      const text = await workerRes.text()
      if (!readOnly && workerRes.status === 200) {
        try {
          const parsed = JSON.parse(text) as Record<string, unknown>
          if (parsed?.success && typeof parsed.resultUrl === 'string') {
            return respond({
              ...parsed,
              resultImage: parsed.resultUrl,
              image: parsed.resultUrl,
            }, workerRes.status)
          }
        } catch {
          // Fall through to raw response
        }
      }
      return new Response(text, {
        status: workerRes.status,
        headers: { ...corsHeaders, 'Content-Type': 'application/json' },
      })
    } catch {
      return respond({
        success: false,
        error: 'Cloudflare try-on worker unavailable',
      }, 502)
    }
  }

  let targetPath = '/api/tryon/render'
  if (readOnly) {
    targetPath = '/api/mannequin/resolve'
  } else if (action === 'derive') {
    targetPath = '/api/mannequin/derive'
  } else if (action === 'legacy' || (typeof body.human_image === 'string' && typeof body.garment_image === 'string')) {
    targetPath = '/try-on'
  }

  const forwardPayload = { ...body }
  delete forwardPayload.action

  try {
    const upstreamRes = await fetch(`${upstreamBase}${targetPath}`, {
      method: 'POST',
      redirect: 'error',
      headers: {
        'Content-Type': 'application/json',
        ...(req.headers.has('idempotency-key') ? { 'Idempotency-Key': req.headers.get('idempotency-key')! } : {}),
        ...(authHeader ? { Authorization: authHeader } : {}),
      },
      body: JSON.stringify(forwardPayload),
      signal: AbortSignal.timeout(readOnly ? 15000 : 145000),
    })

    const text = await upstreamRes.text()
    return new Response(text, {
      status: upstreamRes.status,
      headers: { ...corsHeaders, 'Content-Type': 'application/json' },
    })
  } catch {
    return respond({
      success: false,
      error: 'Upstream mannequin try-on service unavailable',
    }, 502)
  }
})
