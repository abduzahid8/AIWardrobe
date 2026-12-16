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

  const upstreamBase = (
    Deno.env.get('RENDER_API_URL') ||
    Deno.env.get('EXPRESS_API_URL') ||
    ''
  ).trim().replace(/\/+$/, '')

  if (!upstreamBase) {
    return respond({
      success: false,
      error: 'Mannequin try-on backend is not configured',
    }, 503)
  }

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
  if (action && !['resolve', 'render', 'legacy', 'derive'].includes(action)) {
    return respond({ success: false, error: 'Invalid action' }, 400)
  }
  const readOnly = action === 'resolve'
  const denied = await enforceRateLimit(req, {
    feature: readOnly ? 'mannequin-resolve' : 'try-on',
    limit: readOnly ? 60 : 10,
    meterPaidWork: !readOnly,
    headers: corsHeaders,
  })
  if (denied) return denied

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
    const authHeader = req.headers.get('authorization') || ''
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
