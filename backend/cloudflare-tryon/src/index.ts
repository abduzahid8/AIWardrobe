import { authenticateSupabase, AuthError, requirePremiumEntitlement, verifyApiProxy, type WorkerSecrets } from "./auth";
import { resolveGarments } from "./garments";
import { callModal, ModalCallError } from "./modalClient";
import {
  actualRenderCents,
  budgetConfiguration,
  estimateMaxRenderCents,
  getRequest,
  QuotaError,
  reserveRender,
  settleRender,
} from "./quota";
import { InputError } from "./ssrf";
import {
  BUCKET_ID_RE,
  cacheKeyFor,
  cacheObjectKey,
  MODEL_VERSION,
  parseTryOnInput,
  readCachedRender,
  readR2Object,
  resultUrl,
} from "./tryon";

const MAX_API_BODY_BYTES = 64 * 1024;
const MAX_MANNEQUIN_IMAGE_BYTES = 8 * 1024 * 1024;
const MAX_DWPOSE_BYTES = 256 * 1024;

interface RuntimeEnv extends Env, WorkerSecrets {}

function jsonResponse(body: Record<string, unknown>, status = 200): Response {
  return Response.json(body, {
    status,
    headers: {
      "cache-control": "no-store",
      vary: "authorization",
    },
  });
}

async function readJsonBody(request: Request, maxBytes = MAX_API_BODY_BYTES): Promise<{ raw: Uint8Array; value: unknown }> {
  const declared = Number(request.headers.get("content-length"));
  if (Number.isFinite(declared) && declared > maxBytes) {
    throw new InputError("Request body exceeds the allowed size", 413, "REQUEST_TOO_LARGE");
  }
  const raw = new Uint8Array(await request.arrayBuffer());
  if (raw.byteLength > maxBytes) throw new InputError("Request body exceeds the allowed size", 413, "REQUEST_TOO_LARGE");
  let value: unknown;
  try {
    value = JSON.parse(new TextDecoder().decode(raw));
  } catch {
    throw new InputError("Request body must be valid JSON");
  }
  return { raw, value };
}

function errorResponse(error: unknown): Response {
  if (error instanceof AuthError || error instanceof InputError || error instanceof QuotaError) {
    return jsonResponse({ error: error.message, code: error.code }, error.statusCode);
  }
  if (error instanceof ModalCallError) {
    return jsonResponse(
      { error: "Try-on inference provider failed", code: "MODAL_PROVIDER_FAILED" },
      error.definitelyRejected ? 502 : 503,
    );
  }
  console.error(JSON.stringify({ event: "tryon_worker_error", code: "INTERNAL_ERROR" }));
  return jsonResponse({ error: "Try-on service failed", code: "INTERNAL_ERROR" }, 500);
}

function resultPath(visibility: "catalog" | "private", bucketId: string, hash: string): string {
  return `tryon-cache/${visibility}/v1/${bucketId}/${hash}.webp`;
}

async function resolveMannequin(request: Request, env: RuntimeEnv): Promise<Response> {
  const { value } = await readJsonBody(request);
  const body = value as Record<string, unknown>;
  const bucketId = body?.mannequinBucketId;
  if (typeof bucketId !== "string" || !BUCKET_ID_RE.test(bucketId)) {
    throw new InputError("mannequinBucketId is invalid");
  }
  const files = ["front_rgb.png", "left34_rgb.png", "right34_rgb.png"];
  for (const file of files) {
    const object = await env.MANNEQUIN_BANK.head(`mannequins/v1/${bucketId}/${file}`);
    if (!object) throw new InputError("Required mannequin view is missing", 404, "MANNEQUIN_ASSET_MISSING");
  }
  const base = new URL(request.url);
  const assetUrl = (file: string) =>
    new URL(`/v1/mannequin/assets/${bucketId}/${file}`, base).toString();
  return jsonResponse({
    mannequinBucketId: bucketId,
    frontUrl: assetUrl("front_rgb.png"),
    left34Url: assetUrl("left34_rgb.png"),
    right34Url: assetUrl("right34_rgb.png"),
  });
}

async function mannequinAsset(request: Request, env: RuntimeEnv): Promise<Response> {
  const match = new URL(request.url).pathname.match(
    /^\/v1\/mannequin\/assets\/([mf]_h[0-2]_sh[0-2]_wt[0-2]_b[0-3])\/(front_rgb\.png|left34_rgb\.png|right34_rgb\.png)$/,
  );
  if (!match) throw new InputError("Mannequin asset path is invalid", 404, "NOT_FOUND");
  const object = await env.MANNEQUIN_BANK.get(`mannequins/v1/${match[1]}/${match[2]}`);
  if (!object) throw new InputError("Mannequin asset is missing", 404, "MANNEQUIN_ASSET_MISSING");
  return new Response(object.body, {
    headers: {
      "content-type": "image/png",
      "cache-control": "private, max-age=300",
      etag: object.httpEtag,
    },
  });
}

async function getTryOnResult(request: Request, env: RuntimeEnv, userId: string): Promise<Response> {
  const match = new URL(request.url).pathname.match(
    /^\/v1\/tryon\/results\/(catalog|private)\/([mf]_h[0-2]_sh[0-2]_wt[0-2]_b[0-3])\/([0-9a-f]{64})\.webp$/,
  );
  if (!match) throw new InputError("Try-on result path is invalid", 404, "NOT_FOUND");
  const visibility = match[1] as "catalog" | "private";
  const key =
    visibility === "catalog"
      ? resultPath("catalog", match[2], match[3])
      : `tryon-cache/private/v1/${userId}/${match[2]}/${match[3]}.webp`;
  const object = await env.MANNEQUIN_BANK.get(key);
  if (!object) throw new InputError("Try-on result is unavailable", 404, "RESULT_NOT_FOUND");
  return new Response(object.body, {
    headers: {
      "content-type": "image/webp",
      "cache-control": "private, no-store",
      etag: object.httpEtag,
    },
  });
}

async function renderTryOn(
  request: Request,
  env: RuntimeEnv,
  userId: string,
  value: unknown,
): Promise<Response> {
  const input = parseTryOnInput(value);
  const config = budgetConfiguration(env);
  if (!env.MODAL_RENDER_URL || !env.MODAL_SHARED_SECRET) {
    throw new QuotaError("Modal inference is not configured", 503, "PROVIDER_UNAVAILABLE");
  }
  if (config.maxRenderSeconds !== 900) {
    throw new QuotaError("Modal timeout and budget reservation must both be 900 seconds", 503, "BUDGET_CONFIG_INVALID");
  }
  const garments = await resolveGarments(input.garments, env);
  const visibility = garments.every((garment) => garment.source === "catalog") ? "catalog" : "private";
  const hash = await cacheKeyFor(input.mannequinBucketId, input.numTimesteps, garments);
  const objectKey = cacheObjectKey(visibility, input.mannequinBucketId, hash, userId);
  const existing = await getRequest(env.DB, input.requestId);
  if (existing) {
    if (existing.user_id !== userId) {
      throw new QuotaError("Request ID belongs to another user", 409, "IDEMPOTENCY_CONFLICT");
    }
    if (
      existing.status === "succeeded" &&
      existing.cache_visibility === visibility &&
      existing.cache_key === hash
    ) {
      const priorKey =
        existing.cache_visibility === "catalog"
          ? resultPath("catalog", input.mannequinBucketId, existing.cache_key)
          : `tryon-cache/private/v1/${userId}/${input.mannequinBucketId}/${existing.cache_key}.webp`;
      if (await env.MANNEQUIN_BANK.head(priorKey)) {
        return jsonResponse({
          success: true,
          resultUrl: resultUrl(
            request.url,
            existing.cache_visibility,
            input.mannequinBucketId,
            existing.cache_key,
          ),
          cacheHit: true,
          telemetry: { requestId: input.requestId, cacheHit: true },
        });
      }
    }
    throw new QuotaError("Request ID has already been processed", 409, "IDEMPOTENCY_CONFLICT");
  }
  const cached = await readCachedRender(env.MANNEQUIN_BANK, objectKey);
  if (cached) {
    return jsonResponse({
      success: true,
      resultUrl: resultUrl(request.url, visibility, input.mannequinBucketId, hash),
      cacheHit: true,
      telemetry: { ...cached.telemetry, cacheHit: true },
    });
  }

  const reserveCents = estimateMaxRenderCents(
    config.maxRenderSeconds,
    config.pricePerSecond,
    config.startupReserveSeconds,
  );
  const nowMs = Date.now();
  const nowSeconds = Math.floor(nowMs / 1000);
  const usageDate = new Date(nowMs);
  const usageDay = usageDate.toISOString().slice(0, 10);
  const usageMonth = usageDate.toISOString().slice(0, 7);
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
    const personBytes = await readR2Object(
      env.MANNEQUIN_BANK,
      `mannequins/v1/${input.mannequinBucketId}/front_rgb.png`,
      MAX_MANNEQUIN_IMAGE_BYTES,
    );
    const dwposeBytes = await readR2Object(
      env.MANNEQUIN_BANK,
      `mannequins/v1/${input.mannequinBucketId}/dwpose.json`,
      MAX_DWPOSE_BYTES,
    );
    let dwpose: unknown;
    try {
      dwpose = JSON.parse(new TextDecoder().decode(dwposeBytes));
    } catch {
      throw new InputError("Precomputed mannequin pose data is invalid", 503, "MANNEQUIN_POSE_INVALID");
    }
    dispatchStarted = true;
    const modalResult = await callModal(
      env,
      {
        requestId: input.requestId,
        mannequinBucketId: input.mannequinBucketId,
        personBytes,
        dwpose,
        garments: garments.map((garment) => ({
          id: garment.id,
          category: garment.category,
          imageBytes: garment.imageBytes,
        })),
        numTimesteps: input.numTimesteps,
      },
      config.maxRenderSeconds,
    );
    const actualCents = actualRenderCents(
      modalResult.telemetry.totalMs,
      config.pricePerSecond,
      config.startupReserveSeconds,
    );
    if (
      modalResult.telemetry.totalMs > config.maxRenderSeconds * 1000 ||
      actualCents > reserveCents
    ) {
      await settleRender(env.DB, input.requestId, "uncertain", actualCents, Math.floor(Date.now() / 1000));
      settled = true;
      throw new QuotaError("Modal usage exceeded the reserved safety budget", 502, "BUDGET_RESERVATION_EXCEEDED");
    }
    await settleRender(env.DB, input.requestId, "succeeded", actualCents, Math.floor(Date.now() / 1000));
    settled = true;
    const telemetry = {
      ...modalResult.telemetry,
      cacheHit: false,
      chargedCents: actualCents,
      estimatedMaxCents: reserveCents,
    };
    await env.MANNEQUIN_BANK.put(objectKey, modalResult.bytes, {
      httpMetadata: {
        contentType: "image/webp",
        cacheControl: "private, no-store",
      },
      customMetadata: {
        telemetry: JSON.stringify(telemetry),
        model: MODEL_VERSION,
      },
    });
    return jsonResponse({
      success: true,
      resultUrl: resultUrl(request.url, visibility, input.mannequinBucketId, hash),
      cacheHit: false,
      telemetry,
    });
  } catch (error) {
    if (dispatchStarted && !settled) {
      if (error instanceof ModalCallError && error.definitelyRejected) {
        await settleRender(env.DB, input.requestId, "rejected", 0, Math.floor(Date.now() / 1000));
      } else {
        await settleRender(env.DB, input.requestId, "uncertain", 0, Math.floor(Date.now() / 1000));
      }
    } else if (!settled) {
      await settleRender(env.DB, input.requestId, "rejected", 0, Math.floor(Date.now() / 1000));
    }
    throw error;
  }
}

async function fetchHandler(request: Request, env: RuntimeEnv): Promise<Response> {
  const url = new URL(request.url);
  try {
    if (request.method === "POST" && url.pathname === "/v1/tryon/render") {
      const { raw, value } = await readJsonBody(request);
      await verifyApiProxy(request, raw, env);
      const user = await authenticateSupabase(request, env);
      await requirePremiumEntitlement(request, env);
      return await renderTryOn(request, env, user.id, value);
    }
    if (request.method === "POST" && url.pathname === "/v1/mannequin/resolve") {
      await authenticateSupabase(request, env);
      return await resolveMannequin(request, env);
    }
    if (request.method === "GET" && url.pathname.startsWith("/v1/mannequin/assets/")) {
      await authenticateSupabase(request, env);
      return await mannequinAsset(request, env);
    }
    if (request.method === "GET" && url.pathname.startsWith("/v1/tryon/results/")) {
      const user = await authenticateSupabase(request, env);
      return await getTryOnResult(request, env, user.id);
    }
    return jsonResponse({ error: "Not found", code: "NOT_FOUND" }, 404);
  } catch (error) {
    return errorResponse(error);
  }
}

export default {
  fetch: fetchHandler,
};
