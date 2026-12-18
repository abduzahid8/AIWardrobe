import {
  authenticateSupabase,
  AuthError,
  requirePremiumEntitlement,
  verifyApiProxy,
  verifyProxyAuthPayload,
} from './auth';
import { readBounded, resolveGarments } from './garments';
import { callModal, ModalCallError } from './modalClient';
import {
  actualRenderCents,
  budgetConfiguration,
  estimateMaxRenderCents,
  getRequest,
  type ExistingRequest,
  QuotaError,
  reapExpiredReservations,
  reserveRender,
  settleRender,
} from './quota';
import { InputError } from './ssrf';
import {
  BUCKET_ID_RE,
  cacheKeyFor,
  cacheObjectKey,
  MODEL_VERSION,
  parseTryOnInput,
  RENDER_ID_RE,
  readR2Object,
  resultUrl,
} from './tryon';

const MAX_API_BODY_BYTES = 10 * 1024 * 1024;
const MAX_MANNEQUIN_IMAGE_BYTES = 8 * 1024 * 1024;
const MAX_DWPOSE_BYTES = 256 * 1024;

function jsonResponse(body: Record<string, unknown>, status = 200): Response {
  return Response.json(body, {
    status,
    headers: {
      'cache-control': 'no-store',
      vary: 'authorization',
    },
  });
}

async function readJsonBody(
  request: Request,
  maxBytes = MAX_API_BODY_BYTES
): Promise<{ raw: Uint8Array; value: unknown }> {
  const declared = Number(request.headers.get('content-length'));
  if (Number.isFinite(declared) && declared > maxBytes) {
    throw new InputError('Request body exceeds the allowed size', 413, 'REQUEST_TOO_LARGE');
  }
  const raw = await readBounded(request, maxBytes);
  if (raw.byteLength > maxBytes)
    throw new InputError('Request body exceeds the allowed size', 413, 'REQUEST_TOO_LARGE');
  let value: unknown;
  try {
    value = JSON.parse(new TextDecoder().decode(raw));
  } catch {
    throw new InputError('Request body must be valid JSON');
  }
  return { raw, value };
}

function errorResponse(error: unknown): Response {
  if (error instanceof AuthError || error instanceof InputError || error instanceof QuotaError) {
    return jsonResponse({ error: error.message, code: error.code }, error.statusCode);
  }
  if (error instanceof ModalCallError) {
    return jsonResponse(
      { error: 'Try-on inference provider failed', code: 'MODAL_PROVIDER_FAILED' },
      error.definitelyRejected ? 502 : 503
    );
  }
  console.error(JSON.stringify({ event: 'tryon_worker_error', code: 'INTERNAL_ERROR' }));
  return jsonResponse({ error: 'Try-on service failed', code: 'INTERNAL_ERROR' }, 500);
}

function resultPath(visibility: 'catalog' | 'private', bucketId: string, hash: string): string {
  return `tryon-cache/${visibility}/v1/${bucketId}/${hash}.webp`;
}

async function resolveMannequinKey(
  env: Env,
  bucketId: string,
  file: string
): Promise<{ key: string; version: 'studio-male-v3' | 'studio-male-v2' | 'v1' }> {
  if (bucketId.startsWith('m_')) {
    if (file.endsWith('_rgb.png')) {
      const v3Key = `mannequins/v3/${bucketId}/${file}`;
      const v3Head = await env.MANNEQUIN_BANK.head(v3Key);
      if (v3Head) return { key: v3Key, version: 'studio-male-v3' };
    }
    const v2Key = `mannequins/v2/studio_male/${file}`;
    const v2Head = await env.MANNEQUIN_BANK.head(v2Key);
    if (v2Head) return { key: v2Key, version: 'studio-male-v2' };
  }
  return { key: `mannequins/v1/${bucketId}/${file}`, version: 'v1' };
}

async function resolveMannequin(request: Request, env: Env): Promise<Response> {
  const { value } = await readJsonBody(request);
  const body = value as Record<string, unknown>;
  const bucketId = body?.mannequinBucketId;
  if (typeof bucketId === 'string' && (bucketId.startsWith('f_') || bucketId === 'personal')) {
    throw new InputError('Female and personal mannequins have been removed', 410, 'FEATURE_REMOVED');
  }
  if (typeof bucketId !== 'string' || !BUCKET_ID_RE.test(bucketId)) {
    throw new InputError('mannequinBucketId is invalid');
  }
  const requiredFiles = ['front_rgb.png', 'left34_rgb.png', 'right34_rgb.png'];
  await Promise.all(
    requiredFiles.map(async (file) => {
      const { key } = await resolveMannequinKey(env, bucketId, file);
      const object = await env.MANNEQUIN_BANK.head(key);
      if (!object) throw new InputError('Required mannequin view is missing', 404, 'MANNEQUIN_ASSET_MISSING');
    })
  );
  const [sideObj, backObj] = await Promise.all(
    ['side_rgb.png', 'back_rgb.png'].map(async (file) => {
      const { key } = await resolveMannequinKey(env, bucketId, file);
      return env.MANNEQUIN_BANK.head(key);
    })
  );
  const base = new URL(request.url);
  const assetUrl = (file: string) => new URL(`/v1/mannequin/assets/${bucketId}/${file}`, base).toString();
  return jsonResponse({
    mannequinBucketId: bucketId,
    frontUrl: assetUrl('front_rgb.png'),
    left34Url: assetUrl('left34_rgb.png'),
    right34Url: assetUrl('right34_rgb.png'),
    ...(sideObj ? { sideUrl: assetUrl('side_rgb.png') } : {}),
    ...(backObj ? { backUrl: assetUrl('back_rgb.png') } : {}),
  });
}

async function mannequinAsset(request: Request, env: Env): Promise<Response> {
  const pathname = new URL(request.url).pathname;
  if (/^\/v1\/mannequin\/assets\/f_/.test(pathname)) {
    throw new InputError('Female mannequin has been removed', 410, 'FEATURE_REMOVED');
  }
  const match = pathname.match(
    /^\/v1\/mannequin\/assets\/(m_h[0-2]_sh[0-2]_wt[0-2]_b[0-3])\/(front_rgb\.png|left34_rgb\.png|right34_rgb\.png|side_rgb\.png|back_rgb\.png)$/
  );
  if (!match) throw new InputError('Mannequin asset path is invalid', 404, 'NOT_FOUND');
  const { key } = await resolveMannequinKey(env, match[1], match[2]);
  const object = await env.MANNEQUIN_BANK.get(key);
  if (!object) throw new InputError('Mannequin asset is missing', 404, 'MANNEQUIN_ASSET_MISSING');
  return new Response(object.body, {
    headers: {
      'content-type': 'image/png',
      'cache-control': 'private, max-age=300',
      etag: object.httpEtag,
    },
  });
}

// R2 is authoritative. A short-lived POP copy avoids repeated cross-region
// reads of immutable, rights-verified catalog results. No private key, request
// header, user data, or client-supplied response can enter this cache.
function catalogCacheUrl(request: Request, key: string) {
  return new URL('/_internal/' + key, request.url).href;
}

async function warmCatalog(request: Request, key: string, body: BodyInit) {
  if (!key.startsWith('tryon-cache/catalog/v1/')) return;
  await (
    await caches.open('tryon-catalog-v1')
  )
    .put(
      catalogCacheUrl(request, key),
      new Response(body, {
        headers: { 'content-type': 'image/webp', 'cache-control': 'public, max-age=300' },
      })
    )
    .catch(() => undefined);
}

async function cachedCatalog(request: Request, key: string) {
  if (!key.startsWith('tryon-cache/catalog/v1/')) return undefined;
  return (await caches.open('tryon-catalog-v1')).match(catalogCacheUrl(request, key)).catch(() => undefined);
}

async function getTryOnResult(request: Request, env: Env, userId: string): Promise<Response> {
  const match = new URL(request.url).pathname.match(
    /^\/v1\/tryon\/results\/(catalog|private)\/(m_h[0-2]_sh[0-2]_wt[0-2]_b[0-3])\/([0-9a-f]{64})\.webp$/
  );
  if (!match) throw new InputError('Try-on result path is invalid', 404, 'NOT_FOUND');
  const visibility = match[1] as 'catalog' | 'private';
  const candidateKeys =
    visibility === 'catalog'
      ? match[2].startsWith('m_')
        ? [resultPath('catalog', match[2], match[3]), resultPath('catalog', 'studio_male', match[3])]
        : [resultPath('catalog', match[2], match[3])]
      : [`tryon-cache/private/v1/${userId}/${match[2]}/${match[3]}.webp`];
  const noCache = request.headers.get('cache-control') === 'no-cache';
  const headers = {
    'content-type': 'image/webp',
    'cache-control': 'private, no-store',
    vary: 'authorization',
  };
  if (!noCache && visibility === 'catalog') {
    for (const candidateKey of candidateKeys) {
      const edge = await cachedCatalog(request, candidateKey);
      if (edge) return new Response(edge.body, { headers });
    }
  }
  const readStarted = Date.now();
  let object: R2ObjectBody | null = null;
  let resolvedKey = candidateKeys[0];
  for (const candidateKey of candidateKeys) {
    object = await env.MANNEQUIN_BANK.get(candidateKey);
    if (object) {
      resolvedKey = candidateKey;
      break;
    }
  }
  const readMs = Date.now() - readStarted;
  if (!object) throw new InputError('Try-on result is unavailable', 404, 'RESULT_NOT_FOUND');
  if (visibility === 'catalog') {
    const bytes = await object.arrayBuffer();
    await warmCatalog(request, resolvedKey, bytes);
    return new Response(bytes, { headers: { ...headers, 'server-timing': 'r2;dur=' + readMs } });
  }
  return new Response(object.body, { headers });
}

async function renderTryOn(
  request: Request,
  env: Env,
  userId: string,
  value: unknown,
  existing: ExistingRequest | null
): Promise<Response> {
  const input = await parseTryOnInput(value);
  const angleRgbFile = `${input.angle}_rgb.png`;
  const [garments, personAsset, dwposeAsset, maskAsset] = await Promise.all([
    resolveGarments(input.garments, env, userId, request.headers.get('authorization') || ''),
    resolveMannequinKey(env, input.mannequinBucketId, angleRgbFile),
    resolveMannequinKey(env, input.mannequinBucketId, 'dwpose.json'),
    resolveMannequinKey(env, input.mannequinBucketId, 'front_mask.png'),
  ]);
  const usingStudioV2 =
    (personAsset.version === 'studio-male-v3' || personAsset.version === 'studio-male-v2') &&
    dwposeAsset.version === 'studio-male-v2';
  const personPrewarped = personAsset.version === 'studio-male-v3';
  const hasStudioMask = usingStudioV2 && maskAsset.version === 'studio-male-v2';
  const mannequinSalt = usingStudioV2 ? 'studio-male-v6-flux2-klein' : undefined;
  const resultBucket = input.mannequinBucketId;
  const visibility = garments.every((garment) => garment.source === 'catalog') ? 'catalog' : 'private';
  const cacheBucket = resultBucket;
  const hash = await cacheKeyFor(
    cacheBucket,
    input.numTimesteps,
    garments,
    mannequinSalt,
    undefined,
    {
      angle: input.angle,
      fitIntent: input.fitIntent,
      tuckPolicy: input.tuckPolicy,
    }
  );
  const objectKey = cacheObjectKey(visibility, cacheBucket, hash, userId);
  const started = Date.now();
  const edge = await cachedCatalog(request, objectKey);
  if (edge) await edge.body?.cancel();
  const r2Started = Date.now();
  const cached =
    edge ||
    (visibility === 'catalog'
      ? await env.MANNEQUIN_BANK.get(objectKey)
      : await env.MANNEQUIN_BANK.head(objectKey));
  const elapsed = Date.now() - started;
  const originMs = edge ? undefined : Date.now() - r2Started;
  if (
    existing &&
    (existing.user_id !== userId ||
      existing.cache_visibility !== visibility ||
      existing.cache_key !== hash ||
      existing.status !== 'succeeded' ||
      !cached)
  ) {
    throw new QuotaError('Request ID has already been processed', 409, 'IDEMPOTENCY_CONFLICT');
  }
  if (cached) {
    // Warm on the first read as well as on write. Repeated POSTs should not
    // depend on the caller having downloaded the result in between.
    if (!edge && visibility === 'catalog' && 'body' in cached && cached.body) {
      await warmCatalog(request, objectKey, cached.body);
    }
    // Shared cache metadata must never return the original caller's request ID or debit.
    return jsonResponse({
      success: true,
      resultUrl: resultUrl(request.url, visibility, resultBucket, hash),
      cacheHit: true,
      telemetry: {
        requestId: input.requestId,
        cacheHit: true,
        chargedCents: 0,
        cacheLookupMs: elapsed,
        r2ReadMs: originMs,
        cacheTier: edge ? 'edge' : 'r2',
        totalMs: Date.now() - started,
        passes: [],
      },
    });
  }

  let frontDressedBytes: Uint8Array | undefined;
  if (input.angle !== 'front') {
    const frontHash = await cacheKeyFor(
      cacheBucket,
      input.numTimesteps,
      garments,
      mannequinSalt,
      undefined,
      {
        angle: 'front',
        fitIntent: input.fitIntent,
        tuckPolicy: input.tuckPolicy,
      }
    );
    const frontObj = await env.MANNEQUIN_BANK.get(cacheObjectKey(visibility, cacheBucket, frontHash, userId));
    if (!frontObj) {
      throw new InputError('Render front view first before switching angles', 409, 'FRONT_RENDER_REQUIRED');
    }
    frontDressedBytes = new Uint8Array(await frontObj.arrayBuffer());
  }

  const config = budgetConfiguration(env);
  if (!env.MODAL_RENDER_URL || !env.MODAL_SHARED_SECRET) {
    throw new QuotaError('Modal inference is not configured', 503, 'PROVIDER_UNAVAILABLE');
  }
  if (config.maxRenderSeconds !== 900) {
    throw new QuotaError(
      'Modal timeout and budget reservation must both be 900 seconds',
      503,
      'BUDGET_CONFIG_INVALID'
    );
  }
  const reserveCents = estimateMaxRenderCents(
    config.maxRenderSeconds,
    config.pricePerSecond,
    config.startupReserveSeconds
  );
  const nowMs = Date.now();
  const nowSeconds = Math.floor(nowMs / 1000);
  const usageDate = new Date(nowMs);
  const usageDay = usageDate.toISOString().slice(0, 10);
  const usageMonth = usageDate.toISOString().slice(0, 7);
  await reapExpiredReservations(env.DB, nowSeconds);
  await reserveRender(env.DB, {
    requestId: input.requestId,
    userId,
    usageDay,
    usageMonth,
    visibility,
    cacheKey: hash,
    dailyCap: config.dailyCap,
    monthlyCapCents: config.monthlyCapCents,
    reserveCents,
    createdAt: nowSeconds,
  });

  let dispatchStarted = false;
  let settled = false;
  try {
    const [garmentImages, personBytes, dwposeBytes, personMaskBytes] = await Promise.all([
      Promise.all(
        garments.map(async (g) => ({
          id: g.id,
          ...(g.name ? { name: g.name } : {}),
          category: g.category,
          garmentPhotoType: g.garmentPhotoType,
          imageBytes: await g.loadBytes(),
        }))
      ),
      readR2Object(env.MANNEQUIN_BANK, personAsset.key, MAX_MANNEQUIN_IMAGE_BYTES),
      readR2Object(env.MANNEQUIN_BANK, dwposeAsset.key, MAX_DWPOSE_BYTES),
      hasStudioMask
        ? readR2Object(env.MANNEQUIN_BANK, maskAsset.key, MAX_MANNEQUIN_IMAGE_BYTES).catch(() => undefined)
        : Promise.resolve(undefined),
    ]);
    let dwpose: unknown = undefined;
    if (dwposeBytes) {
      try {
        dwpose = JSON.parse(new TextDecoder().decode(dwposeBytes));
      } catch {
        throw new InputError('Precomputed mannequin pose data is invalid', 503, 'MANNEQUIN_POSE_INVALID');
      }
      if (usingStudioV2 && dwpose && typeof dwpose === 'object' && !Array.isArray(dwpose)) {
        (dwpose as Record<string, unknown>).bucketId = input.mannequinBucketId;
      }
    }
    dispatchStarted = true;
    const modalResult = await callModal(
      env,
      {
        requestId: input.requestId,
        mannequinBucketId: resultBucket,
        mode: input.mode,
        angle: input.angle,
        fitIntent: input.fitIntent,
        tuckPolicy: input.tuckPolicy,
        personPrewarped,
        personBytes,
        personMaskBytes,
        ...(frontDressedBytes ? { frontDressedBytes } : {}),
        dwpose,
        garments: garmentImages,
        numTimesteps: input.numTimesteps,
      },
      config.maxRenderSeconds
    );
    const actualCents = actualRenderCents(
      modalResult.telemetry.totalMs,
      config.pricePerSecond,
      config.startupReserveSeconds
    );
    if (modalResult.telemetry.totalMs > config.maxRenderSeconds * 1000 || actualCents > reserveCents) {
      await settleRender(env.DB, input.requestId, 'uncertain', actualCents, Math.floor(Date.now() / 1000));
      settled = true;
      throw new QuotaError(
        'Modal usage exceeded the reserved safety budget',
        502,
        'BUDGET_RESERVATION_EXCEEDED'
      );
    }
    const telemetry = {
      ...modalResult.telemetry,
      cacheHit: false,
      chargedCents: actualCents,
      estimatedMaxCents: reserveCents,
    };
    await env.MANNEQUIN_BANK.put(objectKey, modalResult.bytes, {
      httpMetadata: {
        contentType: 'image/webp',
        cacheControl: 'private, no-store',
      },
      customMetadata: {
        model: MODEL_VERSION,
      },
    });
    await settleRender(env.DB, input.requestId, 'succeeded', actualCents, Math.floor(Date.now() / 1000));
    settled = true;
    if (visibility === 'catalog') await warmCatalog(request, objectKey, new Uint8Array(modalResult.bytes));
    return jsonResponse({
      success: true,
      resultUrl: resultUrl(request.url, visibility, resultBucket, hash),
      cacheHit: false,
      telemetry,
    });
  } catch (error) {
    if (dispatchStarted && !settled) {
      if (error instanceof ModalCallError && error.definitelyRejected) {
        await settleRender(env.DB, input.requestId, 'rejected', 0, Math.floor(Date.now() / 1000));
      } else {
        await settleRender(env.DB, input.requestId, 'uncertain', 0, Math.floor(Date.now() / 1000));
      }
    } else if (!settled) {
      await settleRender(env.DB, input.requestId, 'rejected', 0, Math.floor(Date.now() / 1000));
    }
    throw error;
  }
}

async function fetchHandler(request: Request, env: Env): Promise<Response> {
  const url = new URL(request.url);
  try {
    if (request.method === 'POST' && url.pathname === '/v1/tryon/render') {
      const { raw, value } = await readJsonBody(request);
      await verifyApiProxy(request, raw, env);
      const bodyObj = value as { requestId?: unknown; proxyVerifiedAuth?: unknown };
      const id = bodyObj?.requestId;
      const proxyAuth = verifyProxyAuthPayload(bodyObj?.proxyVerifiedAuth);
      if (proxyAuth) {
        const existing = typeof id === 'string' && RENDER_ID_RE.test(id) ? await getRequest(env.DB, id) : null;
        return await renderTryOn(request, env, proxyAuth.id, value, existing);
      }
      const [user, , existing] = await Promise.all([
        authenticateSupabase(request, env),
        requirePremiumEntitlement(request, env),
        typeof id === 'string' && RENDER_ID_RE.test(id) ? getRequest(env.DB, id) : null,
      ]);
      return await renderTryOn(request, env, user.id, value, existing);
    }
    if (request.method === 'POST' && url.pathname === '/v1/mannequin/derive') {
      return jsonResponse({ error: 'Body derivation has been removed', code: 'FEATURE_REMOVED' }, 410);
    }
    if (request.method === 'POST' && url.pathname === '/v1/mannequin/resolve') {
      await authenticateSupabase(request, env);
      return await resolveMannequin(request, env);
    }
    if (request.method === 'GET' && url.pathname.startsWith('/v1/mannequin/assets/')) {
      await authenticateSupabase(request, env);
      return await mannequinAsset(request, env);
    }
    if (request.method === 'GET' && url.pathname.startsWith('/v1/tryon/results/')) {
      const user = await authenticateSupabase(request, env);
      await requirePremiumEntitlement(request, env);
      return await getTryOnResult(request, env, user.id);
    }
    return jsonResponse({ error: 'Not found', code: 'NOT_FOUND' }, 404);
  } catch (error) {
    return errorResponse(error);
  }
}

async function reapScheduled(env: Env): Promise<void> {
  try {
    const reaped = await reapExpiredReservations(env.DB, Math.floor(Date.now() / 1000));
    console.log(JSON.stringify({ event: 'tryon_reservations_reaped', ...reaped }));
  } catch {
    console.error(JSON.stringify({ event: 'tryon_reservation_reap_failed' }));
  }
}

export default {
  fetch: fetchHandler,
  async scheduled(_controller: ScheduledController, env: Env, ctx: ExecutionContext) {
    ctx.waitUntil(reapScheduled(env));
  },
};
