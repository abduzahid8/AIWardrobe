import { bytesToBase64, hmacMessage, signHmac } from './crypto';
import type { WorkerSecrets } from './auth';

import type { FitIntent, TryOnAngle, TuckPolicy } from './tryon';

export interface ModalGarment {
  id: string;
  name?: string;
  category: 'bottoms' | 'tops' | 'layer' | 'shoes' | 'one-pieces';
  garmentPhotoType?: 'flat-lay' | 'model' | 'auto';
  imageBytes: Uint8Array;
}

export interface ModalRenderInput {
  requestId: string;
  mannequinBucketId: string;
  mode?: 'studio';
  angle?: TryOnAngle;
  fitIntent?: FitIntent;
  tuckPolicy?: TuckPolicy;
  personPrewarped?: boolean;
  personBytes: Uint8Array;
  personMaskBytes?: Uint8Array;
  frontDressedBytes?: Uint8Array;
  dwpose?: unknown;
  garments: ModalGarment[];
  numTimesteps: number;
}

export interface ModalTelemetry {
  requestId: string;
  totalMs: number;
  passes: Array<{ category: string; elapsedMs: number }>;
  model: string;
  modelRevision: string;
  [key: string]: unknown;
}

export class ModalCallError extends Error {
  constructor(
    message: string,
    readonly definitelyRejected: boolean,
    readonly statusCode: number | null
  ) {
    super(message);
  }
}

async function readBounded(response: Response, maxBytes: number): Promise<Uint8Array> {
  const declared = Number(response.headers.get('content-length'));
  if (Number.isFinite(declared) && declared > maxBytes) {
    throw new ModalCallError('Modal output exceeds the configured size limit', false, response.status);
  }
  if (!response.body) return new Uint8Array();
  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  let total = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    total += value.byteLength;
    if (total > maxBytes) {
      await reader.cancel();
      throw new ModalCallError('Modal output exceeds the configured size limit', false, response.status);
    }
    chunks.push(value);
  }
  const result = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    result.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return result;
}

function isWebp(bytes: Uint8Array): boolean {
  return (
    bytes.length >= 12 &&
    String.fromCharCode(...bytes.subarray(0, 4)) === 'RIFF' &&
    String.fromCharCode(...bytes.subarray(8, 12)) === 'WEBP'
  );
}

const MODAL_CALL_ID_RE = /^fc-[a-zA-Z0-9_-]{1,96}$/;

export type ModalAsyncResult =
  | { status: 'pending'; callId: string }
  | { status: 'completed'; bytes: Uint8Array; telemetry: ModalTelemetry };

function buildModalPayload(input: ModalRenderInput, extra?: Record<string, unknown>): Record<string, unknown> {
  return {
    requestId: input.requestId,
    mannequinBucketId: input.mannequinBucketId,
    mode: input.mode ?? 'studio',
    ...(input.angle ? { angle: input.angle } : {}),
    ...(input.fitIntent ? { fitIntent: input.fitIntent } : {}),
    ...(input.tuckPolicy ? { tuckPolicy: input.tuckPolicy } : {}),
    ...(input.personPrewarped !== undefined ? { personPrewarped: input.personPrewarped } : {}),
    photoProcessingConsent: true,
    numTimesteps: input.numTimesteps,
    personImageBase64: bytesToBase64(input.personBytes),
    ...(input.personMaskBytes ? { personMaskBase64: bytesToBase64(input.personMaskBytes) } : {}),
    ...(input.frontDressedBytes ? { frontDressedImageBase64: bytesToBase64(input.frontDressedBytes) } : {}),
    ...(input.dwpose !== undefined ? { precomputedDwpose: input.dwpose } : {}),
    garments: input.garments.map((garment) => ({
      category: garment.category,
      ...(garment.name ? { name: garment.name } : {}),
      garmentPhotoType: garment.garmentPhotoType ?? 'flat-lay',
      imageBase64: bytesToBase64(garment.imageBytes),
    })),
    ...(extra ?? {}),
  };
}

async function postSignedModal(
  env: Env & WorkerSecrets,
  payload: Record<string, unknown>,
  timeoutMs: number,
  fetcher: typeof fetch
): Promise<Response> {
  if (!env.MODAL_RENDER_URL || !env.MODAL_SHARED_SECRET) {
    throw new ModalCallError('Modal inference endpoint is not configured', true, null);
  }
  const body = new TextEncoder().encode(JSON.stringify(payload));
  const timestamp = String(Math.floor(Date.now() / 1000));
  const nonce = crypto.randomUUID();
  const signature = await signHmac(env.MODAL_SHARED_SECRET, hmacMessage(timestamp, nonce, body));
  try {
    return await fetcher(env.MODAL_RENDER_URL, {
      method: 'POST',
      headers: {
        'content-type': 'application/json',
        'x-modal-timestamp': timestamp,
        'x-modal-nonce': nonce,
        'x-modal-signature': signature,
      },
      body,
      redirect: 'manual',
      signal: AbortSignal.timeout(timeoutMs),
    });
  } catch {
    throw new ModalCallError('Modal inference request failed or timed out', false, null);
  }
}

async function parsePendingCallId(response: Response, expectedCallId?: string): Promise<string> {
  try {
    const pending = JSON.parse(new TextDecoder().decode(await readBounded(response, 1024))) as {
      callId?: unknown;
    };
    if (
      typeof pending.callId !== 'string' ||
      !MODAL_CALL_ID_RE.test(pending.callId) ||
      (expectedCallId && pending.callId !== expectedCallId)
    ) {
      throw new Error('Invalid job ID');
    }
    return pending.callId;
  } catch {
    throw new ModalCallError('Modal inference returned an invalid pending job ID', false, 202);
  }
}

async function parseCompletedModalResponse(
  response: Response,
  requestId: string,
  garmentCategories: ReadonlyArray<ModalGarment['category']>,
  startedAtMs: number
): Promise<{ bytes: Uint8Array; telemetry: ModalTelemetry }> {
  if (!response.headers.get('content-type')?.toLowerCase().startsWith('image/webp')) {
    throw new ModalCallError('Modal returned an unsupported image content type', false, response.status);
  }
  let telemetry: ModalTelemetry;
  try {
    telemetry = JSON.parse(response.headers.get('x-modal-telemetry') || '') as ModalTelemetry;
  } catch {
    throw new ModalCallError('Modal response omitted valid latency telemetry', false, response.status);
  }
  if (
    telemetry.requestId !== requestId ||
    !Number.isFinite(telemetry.totalMs) ||
    telemetry.totalMs < 0 ||
    !Array.isArray(telemetry.passes) ||
    telemetry.passes.length !== garmentCategories.length ||
    telemetry.passes.some(
      (pass, i) =>
        pass?.category !== garmentCategories[i] ||
        !Number.isFinite(pass.elapsedMs) ||
        pass.elapsedMs < 0
    )
  ) {
    throw new ModalCallError(
      'Modal response telemetry did not match the render request',
      false,
      response.status
    );
  }
  const actualBytes = await readBounded(response, 16 * 1024 * 1024);
  if (!isWebp(actualBytes)) {
    throw new ModalCallError('Modal response did not contain a valid WebP image', false, response.status);
  }
  // Include cold start, waiting and all polls in the budget estimate.
  telemetry.totalMs = Math.max(telemetry.totalMs, Math.max(0, Date.now() - startedAtMs));
  return { bytes: actualBytes, telemetry };
}

export async function startModalRender(
  env: Env & WorkerSecrets,
  input: ModalRenderInput,
  timeoutMs = 20_000,
  fetcher: typeof fetch = fetch
): Promise<ModalAsyncResult> {
  const started = Date.now();
  const payload = buildModalPayload(input, { asyncMode: true });
  const response = await postSignedModal(env, payload, timeoutMs, fetcher);
  if (response.status === 202) {
    const callId = await parsePendingCallId(response);
    return { status: 'pending', callId };
  }
  if (!response.ok) {
    throw new ModalCallError(
      'Modal inference rejected the request',
      [400, 401, 413, 415, 422].includes(response.status),
      response.status
    );
  }
  const completed = await parseCompletedModalResponse(
    response,
    input.requestId,
    input.garments.map((g) => g.category),
    started
  );
  return { status: 'completed', ...completed };
}

export async function pollModalRender(
  env: Env & WorkerSecrets,
  input: {
    callId: string;
    requestId: string;
    garmentCategories: ReadonlyArray<ModalGarment['category']>;
    pollTimeoutSec?: number;
    startedAtMs?: number;
  },
  fetcher: typeof fetch = fetch
): Promise<ModalAsyncResult> {
  if (typeof input.callId !== 'string' || !MODAL_CALL_ID_RE.test(input.callId)) {
    throw new ModalCallError('Invalid Modal call ID', true, 400);
  }
  const pollTimeoutSec = Math.max(1, Math.min(120, Math.round(input.pollTimeoutSec ?? 5)));
  const started = input.startedAtMs ?? Date.now();
  const response = await postSignedModal(
    env,
    { callId: input.callId, pollTimeoutSec },
    (pollTimeoutSec + 10) * 1000,
    fetcher
  );
  if (response.status === 202) {
    const callId = await parsePendingCallId(response, input.callId);
    return { status: 'pending', callId };
  }
  if (!response.ok) {
    throw new ModalCallError('Modal inference poll failed', false, response.status);
  }
  const completed = await parseCompletedModalResponse(
    response,
    input.requestId,
    input.garmentCategories,
    started
  );
  return { status: 'completed', ...completed };
}

export async function callModal(
  env: Env & WorkerSecrets,
  input: ModalRenderInput,
  maxRenderSeconds: number,
  fetcher: typeof fetch = fetch
): Promise<{ bytes: Uint8Array; telemetry: ModalTelemetry }> {
  if (!env.MODAL_RENDER_URL || !env.MODAL_SHARED_SECRET) {
    throw new ModalCallError('Modal inference endpoint is not configured', true, null);
  }
  const payload = buildModalPayload(input);
  const started = Date.now();
  let response: Response;
  let callId: string | undefined;
  for (let attempt = 0; ; attempt++) {
    const remaining = maxRenderSeconds * 1000 - (Date.now() - started);
    if (remaining <= 0 || attempt > 23) throw new ModalCallError('Inference deadline exceeded', false, null);
    response = await postSignedModal(env, callId ? { callId } : payload, remaining, fetcher);
    if (response.status !== 202) break;
    callId = await parsePendingCallId(response, callId);
    await new Promise((resolve) => setTimeout(resolve, 1500));
  }
  if (!response.ok) {
    throw new ModalCallError(
      'Modal inference rejected the request',
      !callId && [400, 401, 413, 415, 422].includes(response.status),
      response.status
    );
  }
  return parseCompletedModalResponse(
    response,
    input.requestId,
    input.garments.map((g) => g.category),
    started
  );
}
