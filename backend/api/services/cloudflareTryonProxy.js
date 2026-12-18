import { createHmac, randomUUID } from 'node:crypto';

const CATEGORY_BY_SLOT = {
  top: 'tops',
  layer: 'layer',
  bottom: 'bottoms',
  shoes: 'shoes',
  dress: 'one-pieces',
};

function hmac(secret, timestamp, nonce, body) {
  return createHmac('sha256', secret)
    .update(`${timestamp}.${nonce}.`)
    .update(body)
    .digest('hex');
}

function makeWorkerPayload(payload, { idempotencyKey } = {}) {
  const bucketId =
    payload.mannequinBucketId ||
    payload.mannequinSpec?.mannequinBucketId ||
    payload.mannequinSpec?.bucketId;
  const items = payload.garments;
  const garments = Array.isArray(items)
    ? items.filter(g => g.slot !== 'accessory')
      .map((garment) => ({
        id: garment.id,
        ...(typeof garment.name === 'string' && garment.name.trim() ? { name: garment.name.trim() } : {}),
        category: CATEGORY_BY_SLOT[garment.slot] || garment.category,
        source: garment.source || 'user',
        imageUrl: garment.imageUrl || garment.imageUri,
        garmentPhotoType: garment.garmentPhotoType || 'flat-lay',
      }))
    : payload.garments;
  return {
    requestId: payload.requestId || idempotencyKey || randomUUID(),
    mannequinBucketId: bucketId,
    photoProcessingConsent: payload.photoProcessingConsent === true,
    numTimesteps: payload.numTimesteps ?? 4,
    ...(typeof payload.angle === 'string' ? { angle: payload.angle } : {}),
    ...(typeof payload.fitIntent === 'string' ? { fitIntent: payload.fitIntent } : {}),
    ...(typeof payload.tuckPolicy === 'string' ? { tuckPolicy: payload.tuckPolicy } : {}),
    garments,
  };
}

export function createCloudflareTryonProxy(options = {}) {
  return async (payload, context = {}) => {
    const workerUrl = options.workerUrl || process.env.CLOUDFLARE_TRYON_URL;
    const secret = options.proxySecret || process.env.CLOUDFLARE_TRYON_PROXY_SECRET;
    if (!workerUrl || !secret) {
      const error = new Error('Cloudflare try-on provider is not configured');
      error.statusCode = 503;
      error.code = 'TRYON_PROVIDER_UNAVAILABLE';
      throw error;
    }
    const authorization = context.authorization;
    if (typeof authorization !== 'string' || !/^Bearer\s+\S+$/i.test(authorization)) {
      const error = new Error('Supabase authorization is required for try-on');
      error.statusCode = 401;
      error.code = 'UNAUTHORIZED';
      throw error;
    }

    const resolve = context.action === 'resolve';
    const body = JSON.stringify(resolve ? { mannequinBucketId: payload.mannequinBucketId } :
      makeWorkerPayload(payload, {
        idempotencyKey: context.idempotencyKey,
      }),
    );
    const timestamp = String(Math.floor(Date.now() / 1000));
    const nonce = randomUUID();
    let response;
    try {
      const endpoint = new URL(resolve ? '/v1/mannequin/resolve' : '/v1/tryon/render', workerUrl);
      if (endpoint.protocol !== 'https:' || endpoint.username || endpoint.password) throw new Error('Invalid Worker URL');
      response = await (options.fetchImpl || fetch)(endpoint.href, {
        redirect: 'error',
        signal: AbortSignal.timeout(resolve ? 12000 : 930000),
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: authorization,
          'X-API-Timestamp': timestamp,
          'X-API-Nonce': nonce,
          'X-API-Signature': hmac(secret, timestamp, nonce, body),
        },
        body,
      });
    } catch {
      const error = new Error('Cloudflare try-on provider is unavailable');
      error.statusCode = 503;
      error.code = 'TRYON_PROVIDER_UNAVAILABLE';
      throw error;
    }

    let result;
    try {
      result = await response.json();
    } catch {
      const error = new Error('Cloudflare try-on provider returned an invalid response');
      error.statusCode = 502;
      error.code = 'TRYON_PROVIDER_INVALID_RESPONSE';
      throw error;
    }
    if (!response.ok) {
      const error = new Error(
        typeof result?.error === 'string' ? result.error : 'Cloudflare try-on provider rejected the request',
      );
      error.statusCode = response.status;
      error.code = result?.code || 'TRYON_PROVIDER_FAILED';
      throw error;
    }
    if (resolve && result?.mannequinBucketId === payload.mannequinBucketId &&
        [result.frontUrl, result.left34Url, result.right34Url].every(url => typeof url === 'string')) return result;
    if (resolve || !result?.success || typeof result.resultUrl !== 'string') {
      const error = new Error('Cloudflare try-on provider returned an invalid result');
      error.statusCode = 502;
      error.code = 'TRYON_PROVIDER_INVALID_RESPONSE';
      throw error;
    }
    return { ...result, resultImage: result.resultUrl, image: result.resultUrl };
  };
}

export { makeWorkerPayload };
