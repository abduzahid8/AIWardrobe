// =============================================================================
// Mannequin Try-On Edge Proxy
// =============================================================================
// Enforces Supabase Auth + per-minute rate limit + authoritative try-on quota
// (027_authoritative_usage.sql via feature: 'try-on'), then forwards authenticated
// derive/render requests to the configured Node compute backend.
// =============================================================================

import { serve } from 'https://deno.land/std@0.168.0/http/server.ts'
import { enforceRateLimit } from '../_shared/rateLimit.ts'

const corsHeaders = {
  'Access-Control-Allow-Origin': '*',
  'Access-Control-Allow-Headers': 'authorization, x-client-info, apikey, content-type',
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

  const denied = await enforceRateLimit(req, {
    feature: 'try-on',
    limit: 10,
    headers: corsHeaders,
  })
  if (denied) return denied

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
  let targetPath = '/api/tryon/render'
  if (action === 'derive') {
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
      headers: {
        'Content-Type': 'application/json',
        ...(authHeader ? { Authorization: authHeader } : {}),
      },
      body: JSON.stringify(forwardPayload),
      signal: AbortSignal.timeout(25000),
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
