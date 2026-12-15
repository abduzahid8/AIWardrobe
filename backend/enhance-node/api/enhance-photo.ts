import { enhanceGarmentStudio } from '../lib/studioEnhancer.mjs';
import { ENHANCE_MAX_BODY_BYTES, verifyEnhanceTransport } from '../lib/signature.mjs';

const PNG_SIG = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];

function hasValidMagicBytes(buf: Uint8Array): boolean {
  if (buf.length >= 3 && buf[0] === 0xff && buf[1] === 0xd8 && buf[2] === 0xff) {
    return true;
  }
  if (buf.length >= 33 && PNG_SIG.every((b, idx) => buf[idx] === b)) {
    return true;
  }
  return false;
}

export async function POST(request: Request): Promise<Response> {
  const rawSecret = process.env.ENHANCE_COMPUTE_SECRET;
  const secret = typeof rawSecret === 'string' ? rawSecret.trim() : '';
  if (secret.length < 32) {
    return Response.json(
      { error: 'enhance_compute_unconfigured' },
      { status: 503, headers: { 'Cache-Control': 'no-store' } },
    );
  }

  const contentType = (request.headers.get('content-type') || '').split(';')[0].trim().toLowerCase();
  if (contentType !== 'image/jpeg' && contentType !== 'image/png') {
    return Response.json(
      { error: 'unsupported_content_type' },
      { status: 400, headers: { 'Cache-Control': 'no-store' } },
    );
  }

  const declaredLength = Number(request.headers.get('content-length') || 0);
  if (Number.isFinite(declaredLength) && declaredLength > ENHANCE_MAX_BODY_BYTES) {
    return Response.json(
      { error: 'payload_too_large' },
      { status: 413, headers: { 'Cache-Control': 'no-store' } },
    );
  }

  const bodyBytes = new Uint8Array(await request.arrayBuffer());
  if (bodyBytes.byteLength === 0) {
    return Response.json(
      { error: 'empty_body' },
      { status: 400, headers: { 'Cache-Control': 'no-store' } },
    );
  }
  if (bodyBytes.byteLength > ENHANCE_MAX_BODY_BYTES) {
    return Response.json(
      { error: 'payload_too_large' },
      { status: 413, headers: { 'Cache-Control': 'no-store' } },
    );
  }

  const authorized = await verifyEnhanceTransport({
    secret,
    bodyBytes,
    timestamp: request.headers.get('x-enhance-timestamp'),
    nonce: request.headers.get('x-enhance-nonce'),
    signature: request.headers.get('x-enhance-signature'),
  });
  if (!authorized) {
    return Response.json(
      { error: 'unauthorized' },
      { status: 401, headers: { 'Cache-Control': 'no-store' } },
    );
  }

  if (!hasValidMagicBytes(bodyBytes)) {
    return Response.json(
      { error: 'invalid_image_bytes' },
      { status: 400, headers: { 'Cache-Control': 'no-store' } },
    );
  }

  const dewrinkleHeader = (request.headers.get('x-enhance-dewrinkle') || '').trim().toLowerCase();
  const dewrinkle = dewrinkleHeader !== 'false' && dewrinkleHeader !== '0';
  const formatHeader = (request.headers.get('x-enhance-format') || '').trim().toLowerCase();
  const outputFormat: 'jpeg' | 'png' = formatHeader === 'png' ? 'png' : 'jpeg';

  const result = await enhanceGarmentStudio(Buffer.from(bodyBytes), { dewrinkle, outputFormat });
  console.log(
    '[enhance-node]',
    JSON.stringify({
      width: result.width,
      height: result.height,
      mimeType: result.mimeType,
      mode: result.mode,
      dewrinkled: result.dewrinkled,
      latencyMs: result.latencyMs,
    }),
  );

  return new Response(new Uint8Array(result.buffer), {
    status: 200,
    headers: {
      'Content-Type': result.mimeType,
      'Cache-Control': 'no-store',
      'X-Enhance-Width': String(result.width),
      'X-Enhance-Height': String(result.height),
      'X-Enhance-Mode': result.mode,
      'X-Enhance-Dewrinkled': result.dewrinkled ? 'true' : 'false',
      'X-Enhance-Pure-White': '1',
      'X-Enhance-Latency-Ms': String(result.latencyMs),
    },
  });
}
