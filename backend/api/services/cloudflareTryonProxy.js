import { createHmac, randomUUID } from 'node:crypto';

const CATEGORY_BY_SLOT = {
  top: 'tops',
  layer: 'tops',
  bottom: 'bottoms',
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
  const garments = Array.isArray(payload.garments)
    ? payload.garments.map((garment) => ({
        id: garment.id,
        category: garment.category || CATEGORY_BY_SLOT[garment.slot],
        source: garment.source || 'user',
        imageUrl: garment.imageUrl || garment.imageUri,
        garmentPhotoType: 'flat-lay',
      }))
    : payload.garments;
  return {
    requestId: payload.requestId || idempotencyKey || randomUUID(),
    mannequinBucketId: bucketId,
    photoProcessingConsent: payload.photoProcessingConsent === true,
    numTimesteps: payload.numTimesteps ?? 20,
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

    const body = JSON.stringify(
      makeWorkerPayload(payload, {
        idempotencyKey: context.idempotencyKey,
      }),
    );
    const timestamp = String(Math.floor(Date.now() / 1000));
    const nonce = randomUUID();
    let response;
    try {
      response = await (options.fetchImpl || fetch)(workerUrl, {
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
    if (!result?.success || typeof result.resultUrl !== 'string') {
      const error = new Error('Cloudflare try-on provider returned an invalid result');
      error.statusCode = 502;
      error.code = 'TRYON_PROVIDER_INVALID_RESPONSE';
      throw error;
    }
    return result;
  };
}

export { makeWorkerPayload };
