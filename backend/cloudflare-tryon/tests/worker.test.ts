import { env } from 'cloudflare:workers';
import { applyD1Migrations } from 'cloudflare:test';
import { beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';
import { clearAuthCache } from '../src/auth';
import worker from '../src/index';
import { signHmac, hmacMessage, verifyHmac } from '../src/crypto';
import { callModal } from '../src/modalClient';
import { getRequest, reapExpiredReservations, reserveRender, settleRender } from '../src/quota';
import { cacheObjectKey } from '../src/tryon';

const USER_ID = '11111111-1111-4111-8111-111111111111';
const PROXY_SECRET = 'test-api-proxy-secret';
const MODAL_SECRET = 'test-modal-secret';
const encoder = new TextEncoder();

function testEnv(): Env & { API_PROXY_SHARED_SECRET: string; MODAL_SHARED_SECRET: string } {
  return Object.assign(Object.create(env), {
    API_PROXY_SHARED_SECRET: PROXY_SECRET,
    MODAL_SHARED_SECRET: MODAL_SECRET,
    SUPABASE_URL: 'https://project.supabase.co',
    SUPABASE_ANON_KEY: 'test-anon-key',
    GARMENT_URL_HOST_ALLOWLIST: 'images.example.com',
    MODAL_RENDER_URL: 'https://modal.example.test/render',
    MODAL_MONTHLY_CREDIT_CAP_USD: '25',
    MODAL_ESTIMATED_USD_PER_SECOND: '0.001',
    MODAL_MAX_RENDER_SECONDS: '900',
    MODAL_STARTUP_RESERVE_SECONDS: '180',
    TRYON_USER_DAILY_CAP: '5',
  });
}

async function signedRequest(path: string, value: unknown, includeBearer = true): Promise<Request> {
  const rawBody = encoder.encode(JSON.stringify(value));
  const timestamp = String(Math.floor(Date.now() / 1000));
  const nonce = crypto.randomUUID();
  const signature = await signHmac(PROXY_SECRET, hmacMessage(timestamp, nonce, rawBody));
  const headers = new Headers({
    'content-type': 'application/json',
    'x-api-timestamp': timestamp,
    'x-api-nonce': nonce,
    'x-api-signature': signature,
  });
  if (includeBearer) headers.set('authorization', 'Bearer test-user-token');
  return new Request(`https://tryon.example.test${path}`, { method: 'POST', headers, body: rawBody });
}

beforeEach(() => {
  clearAuthCache();
});

function installSupabaseMock(): void {
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL) => {
      const url = new URL(typeof input === 'string' ? input : input instanceof URL ? input.href : input.url);
      if (url.pathname === '/auth/v1/user') {
        return Response.json({ id: USER_ID });
      }
      if (url.pathname === '/rest/v1/rpc/get_subscription_status') {
        return Response.json([{ tier: 'premium', trial_started_at: null }]);
      }
      if (url.hostname === 'images.example.com') {
        return new Response(new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), {
          headers: { 'content-type': 'image/png' },
        });
      }
      throw new Error('Unexpected test fetch target');
    })
  );
}

beforeAll(async () => {
  const migrations = (
    env as Env & {
      TEST_MIGRATIONS: Array<{ name: string; queries: string[] }>;
    }
  ).TEST_MIGRATIONS;
  await applyD1Migrations(env.DB, migrations);
});

describe('Cloudflare try-on Worker', () => {
  it('rejects a missing Supabase JWT after validating the API proxy signature', async () => {
    const request = await signedRequest(
      '/v1/tryon/render',
      {
        requestId: crypto.randomUUID(),
        mannequinBucketId: 'm_h1_sh1_wt1_b1',
        photoProcessingConsent: true,
        garments: [],
      },
      false
    );
    const response = await worker.fetch(request, testEnv());
    expect(response.status).toBe(401);
    expect(((await response.json()) as { code?: string }).code).toBe('UNAUTHORIZED');
  });

  it('blocks private IP garment URLs before making an outbound request', async () => {
    installSupabaseMock();
    const request = await signedRequest('/v1/tryon/render', {
      requestId: crypto.randomUUID(),
      mannequinBucketId: 'm_h1_sh1_wt1_b1',
      photoProcessingConsent: true,
      garments: [
        {
          id: 'private-photo',
          category: 'tops',
          source: 'user',
          imageUrl: 'https://127.0.0.1/garment.png',
          garmentPhotoType: 'flat-lay',
        },
      ],
    });
    const response = await worker.fetch(request, testEnv());
    expect(response.status).toBe(400);
    expect(((await response.json()) as { code?: string }).code).toBe('INVALID_INPUT');
    expect(vi.mocked(fetch)).toHaveBeenCalledTimes(2);
  });

  it('uses a shared catalog cache path but gives each user a separate private cache path', async () => {
    const bucketId = 'm_h1_sh1_wt1_b1';
    const hash = 'a'.repeat(64);
    const publicKeyA = cacheObjectKey('catalog', bucketId, hash, USER_ID);
    const publicKeyB = cacheObjectKey('catalog', bucketId, hash, '22222222-2222-4222-8222-222222222222');
    const privateKeyA = cacheObjectKey('private', bucketId, hash, USER_ID);
    const privateKeyB = cacheObjectKey('private', bucketId, hash, '22222222-2222-4222-8222-222222222222');

    expect(publicKeyA).toBe(`tryon-cache/catalog/v1/${bucketId}/${hash}.webp`);
    expect(publicKeyA).toBe(publicKeyB);
    expect(privateKeyA).toBe(`tryon-cache/private/v1/${USER_ID}/${bucketId}/${hash}.webp`);
    expect(privateKeyA).not.toBe(privateKeyB);

    await env.MANNEQUIN_BANK.put(privateKeyA, new Uint8Array([1, 2, 3]));
    expect(await env.MANNEQUIN_BANK.get(privateKeyB)).toBeNull();
  });

  it('returns HTTP 429 when the D1 per-user daily render limit is exhausted', async () => {
    const day = '2099-01-02';
    const month = '2099-01';
    const input = {
      userId: '33333333-3333-4333-8333-333333333333',
      usageDay: day,
      usageMonth: month,
      visibility: 'private' as const,
      cacheKey: 'b'.repeat(64),
      dailyCap: 5,
      monthlyCapCents: 500,
      reserveCents: 1,
      createdAt: 4_070_908_800,
    };
    for (let count = 0; count < 5; count += 1) {
      await reserveRender(env.DB, { ...input, requestId: crypto.randomUUID() });
    }
    await expect(reserveRender(env.DB, { ...input, requestId: crypto.randomUUID() })).rejects.toMatchObject({
      statusCode: 429,
      code: 'DAILY_QUOTA_EXCEEDED',
    });
  });

  it('rejects monthly reservations that would cross the configured Modal cap', async () => {
    const month = '2099-02';
    const input = {
      userId: '44444444-4444-4444-8444-444444444444',
      usageDay: '2099-02-01',
      usageMonth: month,
      visibility: 'private' as const,
      cacheKey: 'c'.repeat(64),
      dailyCap: 5,
      monthlyCapCents: 5,
      reserveCents: 3,
      createdAt: 4_073_500_800,
    };
    await reserveRender(env.DB, { ...input, requestId: crypto.randomUUID() });
    await expect(reserveRender(env.DB, { ...input, requestId: crypto.randomUUID() })).rejects.toMatchObject({
      statusCode: 429,
      code: 'MONTHLY_BUDGET_EXCEEDED',
    });
  });

  it('signs Modal requests over the exact timestamp, nonce, and body', async () => {
    const imageBytes = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
    const webp = new Uint8Array([0x52, 0x49, 0x46, 0x46, 0, 0, 0, 0, 0x57, 0x45, 0x42, 0x50]);
    const requestId = crypto.randomUUID();
    const responseTelemetry = {
      requestId,
      model: 'fashn-ai/fashn-vton-1.5',
      modelRevision: 'b56146615d758bcdfa0af3083b567c459ac8cde5',
      totalMs: 1200,
      passes: [{ category: 'tops', elapsedMs: 1200 }],
    };
    let signed = false;
    const result = await callModal(
      testEnv(),
      {
        requestId,
        mannequinBucketId: 'm_h1_sh1_wt1_b1',
        personBytes: imageBytes,
        dwpose: { schemaVersion: 'dwpose-keypoints/v1' },
        garments: [{ id: 'top-1', category: 'tops', imageBytes }],
        numTimesteps: 20,
      },
      900,
      async (_input, init) => {
        const headers = new Headers(init?.headers);
        const body = new Uint8Array(init?.body as Uint8Array);
        const timestamp = headers.get('x-modal-timestamp') || '';
        const nonce = headers.get('x-modal-nonce') || '';
        signed = await verifyHmac(
          MODAL_SECRET,
          hmacMessage(timestamp, nonce, body),
          headers.get('x-modal-signature') || ''
        );
        const decoded = JSON.parse(new TextDecoder().decode(body));
        expect(decoded.garments[0].garmentPhotoType).toBe('flat-lay');
        return new Response(webp, {
          headers: {
            'content-type': 'image/webp',
            'x-modal-telemetry': JSON.stringify(responseTelemetry),
          },
        });
      }
    );
    expect(signed).toBe(true);
    expect(result.bytes).toEqual(webp);
    expect(result.telemetry.totalMs).toBe(1200);
  });
});

const bucketId = 'm_h1_sh1_wt1_b1';
const route = '/v1/tryon/render';
const top = {
  id: 'shirt',
  category: 'tops',
  source: 'user',
  imageUrl:
    'https://project.supabase.co/storage/v1/object/authenticated/wardrobe-images/' + USER_ID + '/shirt.png',
};
const makeInput = (garments = [top]) => ({
  mannequinBucketId: bucketId,
  requestId: crypto.randomUUID(),
  photoProcessingConsent: true,
  garments,
});

it('rejects a bad JWT, forged signature, and replay before inference', async () => {
  vi.stubGlobal(
    'fetch',
    vi.fn(async () => new Response(null, { status: 401 }))
  );
  const request = await signedRequest(route, makeInput());
  const replay = new Request(request.url, {
    method: 'POST',
    headers: request.headers,
    body: await request.clone().text(),
  });
  const tampered = new Request(request.url, {
    method: 'POST',
    headers: request.headers,
    body: await request.clone().text(),
  });
  tampered.headers.set('x-api-signature', 'a'.repeat(64));
  expect((await worker.fetch(tampered, testEnv())).status).toBe(401);
  expect(fetch).not.toHaveBeenCalled();
  expect((await worker.fetch(request, testEnv())).status).toBe(401);
  expect(await (await worker.fetch(replay, testEnv())).json()).toMatchObject({ code: 'API_PROXY_REPLAY' });
});

it('rejects expired trials and unapproved catalog or cross-user media', async () => {
  vi.stubGlobal(
    'fetch',
    vi.fn(async () => Response.json({ id: USER_ID, tier: 'free', trial_started_at: '2020-01-01' }))
  );
  expect((await worker.fetch(await signedRequest(route, makeInput()), testEnv())).status).toBe(403);
  clearAuthCache();
  installSupabaseMock();
  for (const garment of [
    { ...top, source: 'catalog' },
    { ...top, imageUrl: top.imageUrl.replace(USER_ID, crypto.randomUUID()) },
    { ...top, source: 'catalog', id: 'basic_white_tshirt' },
  ]) {
    expect((await worker.fetch(await signedRequest(route, makeInput([garment])), testEnv())).status).toBe(
      403
    );
  }
  // 2 auth calls on first iteration (cached for remaining 2) + 1 from expired-trial check
  expect(fetch).toHaveBeenCalledTimes(3);
});

it('returns a real HTTP 429 from the handler without dispatching beyond the configured daily cap', async () => {
  installSupabaseMock();
  const iso = new Date().toISOString();
  await reserveRender(env.DB, {
    userId: USER_ID,
    usageDay: iso.slice(0, 10),
    usageMonth: iso.slice(0, 7),
    visibility: 'private',
    cacheKey: 'd'.repeat(64),
    requestId: crypto.randomUUID(),
    dailyCap: 1,
    monthlyCapCents: 2500,
    reserveCents: 1,
    createdAt: Math.floor(Date.now() / 1000),
  });
  const bindings = testEnv();
  Object.assign(bindings, { TRYON_USER_DAILY_CAP: '1' });
  const response = await worker.fetch(
    await signedRequest(
      route,
      makeInput([
        { ...top, id: 'basic_white_tshirt', source: 'catalog', imageUrl: 'asset://basic_white_tshirt' },
      ])
    ),
    bindings
  );
  expect(response.status).toBe(429);
  expect(await response.json()).toMatchObject({ code: 'DAILY_QUOTA_EXCEEDED' });
  expect(fetch).toHaveBeenCalledTimes(2);
});

it('resolves all three private views and never serves pose via the image proxy', async () => {
  installSupabaseMock();
  for (const angle of ['front', 'left34', 'right34']) {
    await env.MANNEQUIN_BANK.put('mannequins/v1/' + bucketId + '/' + angle + '_rgb.png', 'png');
  }
  const response = await worker.fetch(await signedRequest('/v1/mannequin/resolve', makeInput()), testEnv());
  const views = (await response.json()) as { frontUrl: string; left34Url: string; right34Url: string };
  expect(views.left34Url).toContain('left34_rgb.png');
  expect(views.right34Url).toContain('right34_rgb.png');
  expect((await worker.fetch(new Request(views.frontUrl), testEnv())).status).toBe(401);
  const headers = { authorization: 'Bearer jwt' };
  expect((await worker.fetch(new Request(views.frontUrl, { headers }), testEnv())).status).toBe(200);
  expect(
    (
      await worker.fetch(
        new Request(views.frontUrl.replace('front_rgb.png', 'dwpose.json'), { headers }),
        testEnv()
      )
    ).status
  ).toBe(404);
});

it('uses the actual bank filename, owner RLS, mixed private cache and zero-charge repeats', async () => {
  const png = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  const { sha256Hex } = await import('../src/crypto');
  const pants = {
    id: 'pants',
    source: 'catalog',
    category: 'bottoms',
    imageUrl: 'https://images.example.com/pants.png',
  };
  await env.MANNEQUIN_BANK.put(
    'catalog-tryon/approved/v1/pants.json',
    JSON.stringify({
      skuId: 'pants',
      category: 'bottoms',
      publicInferenceAllowed: true,
      rightsBasis: 'test fixture',
      imageUrl: pants.imageUrl,
      sourceImageSha256: await sha256Hex(png),
    })
  );
  const prefix = 'mannequins/v1/' + bucketId;
  await env.MANNEQUIN_BANK.put(prefix + '/front_rgb.png', png);
  await env.MANNEQUIN_BANK.put(prefix + '/dwpose.json', JSON.stringify({ bucketId }));
  let dispatches = 0;
  let owner = USER_ID;
  vi.stubGlobal(
    'fetch',
    vi.fn(async (url: URL | string, init: RequestInit) => {
      const path = new URL(url).pathname;
      if (path === '/auth/v1/user') return Response.json({ id: owner });
      if (path.includes('get_subscription_status')) return Response.json({ tier: 'premium' });
      if (path.endsWith('.png')) {
        expect(init.redirect).toBe('manual');
        expect(new Headers(init.headers).get('authorization')).toBe(
          path.includes('wardrobe-images') ? 'Bearer test-user-token' : null
        );
        return new Response(png, { headers: { 'content-type': 'image/png' } });
      }
      dispatches++;
      const body = JSON.parse(new TextDecoder().decode(init.body as Uint8Array));
      expect(body.precomputedDwpose.bucketId).toBe(bucketId);
      expect(body.garments.map((g: { category: string }) => g.category)).toEqual(['bottoms', 'tops']);
      const telemetry = {
        requestId: body.requestId,
        totalMs: 150,
        passes: [
          { category: 'bottoms', elapsedMs: 80 },
          { category: 'tops', elapsedMs: 70 },
        ],
      };
      return new Response('RIFF0000WEBP', {
        headers: { 'content-type': 'image/webp', 'x-modal-telemetry': JSON.stringify(telemetry) },
      });
    })
  );
  const input = makeInput([top, pants]);
  const render = async (data: typeof input) => worker.fetch(await signedRequest(route, data), testEnv());
  const first = await render(input);
  expect(first.status, await first.clone().text()).toBe(200);
  const { resultUrl } = (await first.json()) as { resultUrl: string };
  expect(resultUrl).toContain('/results/private/');
  const second = makeInput([pants, top]);
  expect(await (await render(second)).json()).toMatchObject({
    cacheHit: true,
    telemetry: { requestId: second.requestId, chargedCents: 0 },
    resultUrl,
  });
  expect(dispatches).toBe(1);
  const retrieve = async () =>
    worker.fetch(new Request(resultUrl, { headers: { authorization: `Bearer token-${owner}` } }), testEnv());
  expect((await retrieve()).status).toBe(200);
  owner = crypto.randomUUID();
  expect((await retrieve()).status).toBe(404);
});

it('polls a signed Modal continuation without resending garments or starting another GPU job', async () => {
  const requestId = crypto.randomUUID();
  let calls = 0;
  const bytes = new Uint8Array([137, 80, 78, 71]);
  await callModal(
    testEnv(),
    {
      requestId,
      mannequinBucketId: bucketId,
      personBytes: bytes,
      dwpose: {},
      garments: [{ id: 'sample', category: 'tops', imageBytes: bytes }],
      numTimesteps: 20,
    },
    900,
    async (_url, init) => {
      const data = JSON.parse(new TextDecoder().decode(init?.body as Uint8Array));
      if (++calls === 1) {
        expect(data.garments).toHaveLength(1);
        return Response.json({ callId: 'fc-example' }, { status: 202 });
      }
      expect(data).toEqual({ callId: 'fc-example' });
      return new Response('RIFF0000WEBP', {
        headers: {
          'content-type': 'image/webp',
          'x-modal-telemetry': JSON.stringify({
            requestId,
            totalMs: 42,
            passes: [{ category: 'tops', elapsedMs: 42 }],
          }),
        },
      });
    }
  );
  expect(calls).toBe(2);
});

it('hydrates only authenticated verified catalog responses into the edge cache', async () => {
  installSupabaseMock();
  const hash = 'e'.repeat(64);
  const path = '/v1/tryon/results/catalog/' + bucketId + '/' + hash + '.webp';
  const url = 'https://tryon.example.test' + path;
  const auth = { headers: { authorization: 'Bearer user' } };
  const key = cacheObjectKey('catalog', bucketId, hash, USER_ID);
  await env.MANNEQUIN_BANK.put(key, 'RIFF0000WEBP');
  const res = await worker.fetch(new Request(url, auth), testEnv());
  expect(new Uint8Array(await res.arrayBuffer())).toEqual(encoder.encode('RIFF0000WEBP'));
  expect(res.headers.get('cache-control')).toContain('no-store');
  expect((await worker.fetch(new Request(url), testEnv())).status).toBe(401);
  expect(
    await (await caches.open('tryon-catalog-v1')).match('https://tryon.example.test/_internal/' + key)
  ).toBeTruthy();
});

it('reaps expired reserved rows, keeps fresh ones, and releases budget', async () => {
  const t0 = 4_102_444_800;
  const month = '2099-05';
  const oldId = crypto.randomUUID();
  const freshId = crypto.randomUUID();
  const base = {
    userId: '55555555-5555-4555-8555-555555555555',
    usageDay: '2099-05-01',
    usageMonth: month,
    visibility: 'private' as const,
    cacheKey: 'f'.repeat(64),
    dailyCap: 5,
    monthlyCapCents: 2500,
    reserveCents: 10,
  };
  await reserveRender(env.DB, { ...base, requestId: oldId, createdAt: t0 });
  await reserveRender(env.DB, { ...base, requestId: freshId, createdAt: t0 + 3500 });
  await reapExpiredReservations(env.DB, t0 + 3601);
  expect((await getRequest(env.DB, oldId))?.status).toBe('rejected');
  expect((await getRequest(env.DB, freshId))?.status).toBe('reserved');
  const budget = await env.DB.prepare(
    'SELECT reserved_cents, spent_cents FROM modal_monthly_budget WHERE usage_month = ?'
  )
    .bind(month)
    .first<{ reserved_cents: number; spent_cents: number }>();
  expect(budget).toMatchObject({ reserved_cents: 10, spent_cents: 0 });
  await reapExpiredReservations(env.DB, t0 + 3601);
  expect((await getRequest(env.DB, freshId))?.status).toBe('reserved');
});

it('terminally settles expired uncertain rows at the full reserved amount', async () => {
  const t0 = 4_102_444_800;
  const month = '2099-06';
  const id = crypto.randomUUID();
  await reserveRender(env.DB, {
    requestId: id,
    userId: '66666666-6666-4666-8666-666666666666',
    usageDay: '2099-06-01',
    usageMonth: month,
    visibility: 'private',
    cacheKey: 'a'.repeat(64),
    dailyCap: 5,
    monthlyCapCents: 2500,
    reserveCents: 54,
    createdAt: t0,
  });
  await settleRender(env.DB, id, 'uncertain', 0, t0 + 600);
  const budgetFor = () =>
    env.DB.prepare('SELECT reserved_cents, spent_cents FROM modal_monthly_budget WHERE usage_month = ?')
      .bind(month)
      .first<{ reserved_cents: number; spent_cents: number }>();
  expect(await budgetFor()).toMatchObject({ reserved_cents: 54, spent_cents: 0 });
  await reapExpiredReservations(env.DB, t0 + 3601);
  const row = await env.DB.prepare('SELECT status, actual_cents FROM tryon_requests WHERE request_id = ?')
    .bind(id)
    .first<{ status: string; actual_cents: number }>();
  expect(row).toMatchObject({ status: 'succeeded', actual_cents: 54 });
  expect(await budgetFor()).toMatchObject({ reserved_cents: 0, spent_cents: 54 });
});

it('hourly scheduled handler reaps expired reservations', async () => {
  const now = Math.floor(Date.now() / 1000);
  const id = crypto.randomUUID();
  await reserveRender(env.DB, {
    requestId: id,
    userId: '77777777-7777-4777-8777-777777777777',
    usageDay: '2099-07-01',
    usageMonth: '2099-07',
    visibility: 'private',
    cacheKey: 'b'.repeat(64),
    dailyCap: 5,
    monthlyCapCents: 2500,
    reserveCents: 7,
    createdAt: now - 7200,
  });
  const waits: Promise<unknown>[] = [];
  const ctx = {
    waitUntil: (promise: Promise<unknown>) => waits.push(promise),
    passThroughOnException: () => undefined,
  } as unknown as ExecutionContext;
  const controller = { cron: '0 * * * *', scheduledTime: now * 1000, noRetry: () => undefined } as unknown as ScheduledController;
  await worker.scheduled(controller, testEnv(), ctx);
  await Promise.all(waits);
  expect((await getRequest(env.DB, id))?.status).toBe('rejected');
});

it('returns 410 Gone for removed personal mode, female buckets, and /v1/mannequin/derive', async () => {
  installSupabaseMock();
  const deriveRes = await worker.fetch(
    await signedRequest('/v1/mannequin/derive', { genderModel: 'male', photoProcessingConsent: true }),
    testEnv()
  );
  expect(deriveRes.status).toBe(410);
  expect(await deriveRes.json()).toMatchObject({ code: 'FEATURE_REMOVED' });

  const femaleRes = await worker.fetch(
    await signedRequest('/v1/tryon/render', {
      requestId: crypto.randomUUID(),
      mannequinBucketId: 'f_h1_sh1_wt1_b1',
      photoProcessingConsent: true,
      garments: [{ id: 'g1', category: 'tops', source: 'user', imageUrl: 'https://images.example.com/a.png' }],
    }),
    testEnv()
  );
  expect(femaleRes.status).toBe(410);

  const personalRes = await worker.fetch(
    await signedRequest('/v1/tryon/render', {
      requestId: crypto.randomUUID(),
      mannequinBucketId: 'm_h1_sh1_wt1_b1',
      mode: 'personal',
      photoProcessingConsent: true,
      garments: [{ id: 'g1', category: 'tops', source: 'user', imageUrl: 'https://images.example.com/a.png' }],
    }),
    testEnv()
  );
  expect(personalRes.status).toBe(410);
});

it('uses HMAC-signed proxyVerifiedAuth to skip duplicate Supabase auth roundtrips and enforces tier', async () => {
  const fetchSpy = vi.fn(async () => new Response('unexpected', { status: 500 }));
  vi.stubGlobal('fetch', fetchSpy);

  const denied = await worker.fetch(
    await signedRequest(
      '/v1/tryon/render',
      {
        requestId: crypto.randomUUID(),
        mannequinBucketId: 'm_h1_sh1_wt1_b1',
        photoProcessingConsent: true,
        proxyVerifiedAuth: { userId: USER_ID, tier: 'free' },
        garments: [{ id: 'basic_white_tshirt', category: 'tops', source: 'catalog', imageUrl: 'asset://basic_white_tshirt' }],
      },
      false
    ),
    testEnv()
  );
  expect(denied.status).toBe(403);
  expect(await denied.json()).toMatchObject({ code: 'UPGRADE_REQUIRED' });
  expect(fetchSpy).not.toHaveBeenCalled();
});

it('shares canonical studio_male R2 catalog cache across different m_* bucket IDs', async () => {
  const bucketA = 'm_h0_sh0_wt0_b0';
  const bucketB = 'm_h2_sh2_wt2_b3';
  const png = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  const env = testEnv();
  await env.MANNEQUIN_BANK.put('mannequins/v2/studio_male/front_rgb.png', png);
  await env.MANNEQUIN_BANK.put('mannequins/v2/studio_male/dwpose.json', JSON.stringify({}));
  await env.MANNEQUIN_BANK.put('mannequins/v2/studio_male/front_mask.png', png);
  const { sha256Hex } = await import('../src/crypto');
  const pants = {
    id: 'pants',
    source: 'catalog',
    category: 'bottoms',
    imageUrl: 'https://images.example.com/pants.png',
  };
  await env.MANNEQUIN_BANK.put(
    'catalog-tryon/approved/v1/pants.json',
    JSON.stringify({
      skuId: 'pants',
      category: 'bottoms',
      publicInferenceAllowed: true,
      rightsBasis: 'test fixture',
      imageUrl: pants.imageUrl,
      sourceImageSha256: await sha256Hex(png),
    })
  );
  let modalCalls = 0;
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
      if (url.endsWith('/auth/v1/user')) return Response.json({ id: USER_ID });
      if (url.endsWith('/rest/v1/rpc/get_subscription_status')) return Response.json({ tier: 'premium' });
      if (url.endsWith('/pants.png')) return new Response(png, { headers: { 'content-type': 'image/png' } });
      if (url.includes('modal.example.test')) {
        modalCalls += 1;
        const rawBody = typeof init?.body === 'string' ? init.body : new TextDecoder().decode(init?.body as Uint8Array);
        const body = JSON.parse(rawBody);
        return new Response('RIFF0000WEBP', {
          status: 200,
          headers: {
            'content-type': 'image/webp',
            'x-modal-telemetry': JSON.stringify({
              requestId: body.requestId,
              totalMs: 12000,
              passes: [{ category: 'bottoms', elapsedMs: 12000 }],
            }),
          },
        });
      }
      return new Response('unexpected', { status: 500 });
    })
  );

  const firstRes = await worker.fetch(
    await signedRequest('/v1/tryon/render', {
      requestId: crypto.randomUUID(),
      mannequinBucketId: bucketA,
      photoProcessingConsent: true,
      garments: [pants],
    }),
    env
  );
  expect(firstRes.status, await firstRes.clone().text()).toBe(200);
  const firstJson = (await firstRes.json()) as { cacheHit: boolean; resultUrl: string };
  expect(firstJson.cacheHit).toBe(false);
  expect(firstJson.resultUrl).toContain(`/v1/tryon/results/catalog/${bucketA}/`);
  expect(modalCalls).toBe(1);

  const secondRes = await worker.fetch(
    await signedRequest('/v1/tryon/render', {
      requestId: crypto.randomUUID(),
      mannequinBucketId: bucketB,
      photoProcessingConsent: true,
      garments: [pants],
    }),
    env
  );
  expect(secondRes.status).toBe(200);
  const secondJson = (await secondRes.json()) as { cacheHit: boolean; resultUrl: string; telemetry: { chargedCents: number } };
  // Distinct body buckets do NOT collapse onto studio_male; each bucket has its own proportion cache
  expect(secondJson.cacheHit).toBe(false);
  expect(secondJson.resultUrl).toContain(`/v1/tryon/results/catalog/${bucketB}/`);
  expect(modalCalls).toBe(2);

  // Repeat on bucketB hits bucketB's shared catalog cache
  const repeatBRes = await worker.fetch(
    await signedRequest('/v1/tryon/render', {
      requestId: crypto.randomUUID(),
      mannequinBucketId: bucketB,
      photoProcessingConsent: true,
      garments: [pants],
    }),
    env
  );
  expect(repeatBRes.status).toBe(200);
  const repeatBJson = (await repeatBRes.json()) as { cacheHit: boolean; resultUrl: string; telemetry: { chargedCents: number } };
  expect(repeatBJson.cacheHit).toBe(true);
  expect(repeatBJson.telemetry.chargedCents).toBe(0);
  expect(modalCalls).toBe(2);

  const getRes = await worker.fetch(
    new Request(secondJson.resultUrl, { headers: { authorization: 'Bearer user-jwt' } }),
    env
  );
  expect(getRes.status).toBe(200);
});

it('requires front render (409 FRONT_RENDER_REQUIRED) before multi-angle and forwards frontDressedImageBase64 + fit/tuck/prewarped', async () => {
  const bucket = 'm_h2_sh2_wt2_b3';
  const png = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  const env = testEnv();
  const { sha256Hex } = await import('../src/crypto');
  await env.MANNEQUIN_BANK.put(`mannequins/v3/${bucket}/front_rgb.png`, png);
  await env.MANNEQUIN_BANK.put(`mannequins/v3/${bucket}/left34_rgb.png`, png);
  await env.MANNEQUIN_BANK.put(`mannequins/v2/studio_male/front_mask.png`, png);
  await env.MANNEQUIN_BANK.put(`mannequins/v2/studio_male/dwpose.json`, JSON.stringify({}));
  const pants = {
    id: 'pants-v2',
    category: 'bottoms',
    source: 'catalog',
    imageUrl: 'https://images.example.com/pants-v2.png',
  };
  await env.MANNEQUIN_BANK.put(
    'catalog-tryon/approved/v1/pants-v2.json',
    JSON.stringify({
      skuId: 'pants-v2',
      category: 'bottoms',
      publicInferenceAllowed: true,
      rightsBasis: 'test fixture',
      imageUrl: pants.imageUrl,
      sourceImageSha256: await sha256Hex(png),
    })
  );

  const modalPayloads: Array<Record<string, unknown>> = [];
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
      if (url.endsWith('/auth/v1/user')) return Response.json({ id: USER_ID });
      if (url.endsWith('/rest/v1/rpc/get_subscription_status')) return Response.json({ tier: 'premium' });
      if (url.endsWith('/pants-v2.png')) return new Response(png, { headers: { 'content-type': 'image/png' } });
      if (url.includes('modal.example.test')) {
        const rawBody = typeof init?.body === 'string' ? init.body : new TextDecoder().decode(init?.body as Uint8Array);
        const body = JSON.parse(rawBody) as Record<string, unknown>;
        modalPayloads.push(body);
        return new Response('RIFF0000WEBP', {
          status: 200,
          headers: {
            'content-type': 'image/webp',
            'x-modal-telemetry': JSON.stringify({
              requestId: body.requestId,
              totalMs: 12000,
              passes: [{ category: 'bottoms', elapsedMs: 12000 }],
            }),
          },
        });
      }
      return new Response('unexpected', { status: 500 });
    })
  );

  // 1. Uncached left34 without front render -> 409 FRONT_RENDER_REQUIRED, 0 Modal calls
  const uncachedAngleRes = await worker.fetch(
    await signedRequest('/v1/tryon/render', {
      requestId: crypto.randomUUID(),
      mannequinBucketId: bucket,
      photoProcessingConsent: true,
      angle: 'three_quarter',
      fitIntent: 'oversized',
      tuckPolicy: 'untucked',
      garments: [pants],
    }),
    env
  );
  expect(uncachedAngleRes.status).toBe(409);
  const errJson = (await uncachedAngleRes.json()) as { code: string };
  expect(errJson.code).toBe('FRONT_RENDER_REQUIRED');
  expect(modalPayloads).toHaveLength(0);

  // 2. Render front with oversized + untucked -> v3 prewarped=true
  const frontRes = await worker.fetch(
    await signedRequest('/v1/tryon/render', {
      requestId: crypto.randomUUID(),
      mannequinBucketId: bucket,
      photoProcessingConsent: true,
      fitIntent: 'oversized',
      tuckPolicy: 'untucked',
      garments: [pants],
    }),
    env
  );
  expect(frontRes.status, await frontRes.clone().text()).toBe(200);
  expect(modalPayloads).toHaveLength(1);
  expect(modalPayloads[0].angle).toBe('front');
  expect(modalPayloads[0].fitIntent).toBe('oversized');
  expect(modalPayloads[0].tuckPolicy).toBe('untucked');
  expect(modalPayloads[0].personPrewarped).toBe(true);
  expect(modalPayloads[0].frontDressedImageBase64).toBeUndefined();

  // 3. Now three_quarter succeeds using server-side front lookup
  const angleRes = await worker.fetch(
    await signedRequest('/v1/tryon/render', {
      requestId: crypto.randomUUID(),
      mannequinBucketId: bucket,
      photoProcessingConsent: true,
      angle: 'three_quarter',
      fitIntent: 'oversized',
      tuckPolicy: 'untucked',
      garments: [pants],
    }),
    env
  );
  expect(angleRes.status, await angleRes.clone().text()).toBe(200);
  expect(modalPayloads).toHaveLength(2);
  expect(modalPayloads[1].angle).toBe('left34');
  expect(modalPayloads[1].personPrewarped).toBe(true);
  expect(typeof modalPayloads[1].frontDressedImageBase64).toBe('string');
});

it('supports async POST /v1/tryon/jobs (202 pending) -> POST /v1/tryon/jobs/poll (200 completed) with HMAC jobToken ownership & idempotency', async () => {
  const asyncUserId = '88888888-8888-4888-8888-888888888888';
  const bucket = 'm_h1_sh1_wt1_b1';
  const png = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  const env = testEnv();
  const { sha256Hex } = await import('../src/crypto');
  await env.MANNEQUIN_BANK.put(`mannequins/v1/${bucket}/front_rgb.png`, png);
  await env.MANNEQUIN_BANK.put(`mannequins/v1/${bucket}/dwpose.json`, JSON.stringify({ bucketId: bucket }));
  const asyncTop = {
    id: 'async-shirt-1',
    category: 'tops',
    source: 'catalog',
    imageUrl: 'https://images.example.com/async-shirt.png',
  };
  await env.MANNEQUIN_BANK.put(
    'catalog-tryon/approved/v1/async-shirt-1.json',
    JSON.stringify({
      skuId: 'async-shirt-1',
      category: 'tops',
      publicInferenceAllowed: true,
      rightsBasis: 'test fixture',
      imageUrl: asyncTop.imageUrl,
      sourceImageSha256: await sha256Hex(png),
    })
  );

  let modalCalls = 0;
  let capturedReqId = '';
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
      if (url.endsWith('/auth/v1/user')) return Response.json({ id: asyncUserId });
      if (url.endsWith('/rest/v1/rpc/get_subscription_status')) return Response.json({ tier: 'premium' });
      if (url.endsWith('/async-shirt.png')) return new Response(png, { headers: { 'content-type': 'image/png' } });
      if (url.includes('modal.example.test')) {
        modalCalls += 1;
        const body = JSON.parse(new TextDecoder().decode(init?.body as Uint8Array)) as Record<string, unknown>;
        if (modalCalls === 1) {
          expect(body.asyncMode).toBe(true);
          capturedReqId = String(body.requestId);
          return Response.json({ callId: 'fc-async-job-1' }, { status: 202 });
        }
        if (modalCalls === 2) {
          expect(body).toEqual({ callId: 'fc-async-job-1', pollTimeoutSec: 5 });
          return Response.json({ callId: 'fc-async-job-1' }, { status: 202 });
        }
        expect(body).toEqual({ callId: 'fc-async-job-1', pollTimeoutSec: 5 });
        return new Response('RIFF0000WEBP', {
          status: 200,
          headers: {
            'content-type': 'image/webp',
            'x-modal-telemetry': JSON.stringify({
              requestId: capturedReqId,
              totalMs: 4500,
              passes: [{ category: 'tops', elapsedMs: 4500 }],
            }),
          },
        });
      }
      return new Response('unexpected', { status: 500 });
    })
  );

  const reqId = crypto.randomUUID();
  const startRes = await worker.fetch(
    await signedRequest('/v1/tryon/jobs', {
      requestId: reqId,
      mannequinBucketId: bucket,
      photoProcessingConsent: true,
      garments: [asyncTop],
    }),
    env
  );
  expect(startRes.status, await startRes.clone().text()).toBe(202);
  const startBody = (await startRes.json()) as {
    success: boolean;
    status: string;
    jobToken: string;
    retryAfterMs: number;
  };
  expect(startBody).toMatchObject({ success: true, status: 'pending', retryAfterMs: 3000 });
  expect(typeof startBody.jobToken).toBe('string');
  expect((await getRequest(env.DB, reqId))?.status).toBe('reserved');

  // Tampered jobToken rejected with 401
  const badSigRes = await worker.fetch(
    await signedRequest('/v1/tryon/jobs/poll', {
      jobToken: startBody.jobToken.slice(0, -4) + 'dead',
      proxyVerifiedAuth: { userId: asyncUserId, tier: 'premium' },
    }),
    env
  );
  expect(badSigRes.status).toBe(401);

  // Wrong userId rejected with 403 JOB_FORBIDDEN
  const wrongUserRes = await worker.fetch(
    await signedRequest('/v1/tryon/jobs/poll', {
      jobToken: startBody.jobToken,
      proxyVerifiedAuth: { userId: '99999999-9999-4999-8999-999999999999', tier: 'premium' },
    }),
    env
  );
  expect(wrongUserRes.status).toBe(403);
  expect(await wrongUserRes.json()).toMatchObject({ code: 'JOB_FORBIDDEN' });

  // First poll -> still pending 202
  const poll1 = await worker.fetch(
    await signedRequest('/v1/tryon/jobs/poll', {
      jobToken: startBody.jobToken,
      proxyVerifiedAuth: { userId: asyncUserId, tier: 'premium' },
    }),
    env
  );
  expect(poll1.status).toBe(202);
  expect(await poll1.json()).toMatchObject({ success: true, status: 'pending', retryAfterMs: 3000 });

  // Second poll -> completed 200, writes R2 & settles D1 succeeded
  const poll2 = await worker.fetch(
    await signedRequest('/v1/tryon/jobs/poll', {
      jobToken: startBody.jobToken,
      proxyVerifiedAuth: { userId: asyncUserId, tier: 'premium' },
    }),
    env
  );
  expect(poll2.status, await poll2.clone().text()).toBe(200);
  const poll2Body = (await poll2.json()) as {
    success: boolean;
    status: string;
    resultUrl: string;
    cacheHit: boolean;
  };
  expect(poll2Body.success).toBe(true);
  expect(poll2Body.status).toBe('completed');
  expect(poll2Body.cacheHit).toBe(false);
  expect(poll2Body.resultUrl).toContain(`/v1/tryon/results/catalog/${bucket}/`);
  expect((await getRequest(env.DB, reqId))?.status).toBe('succeeded');

  // Idempotent re-poll after completion returns 200 without hitting Modal again
  const poll3 = await worker.fetch(
    await signedRequest('/v1/tryon/jobs/poll', {
      jobToken: startBody.jobToken,
      proxyVerifiedAuth: { userId: asyncUserId, tier: 'premium' },
    }),
    env
  );
  expect(poll3.status).toBe(200);
  expect(await poll3.json()).toMatchObject({
    success: true,
    status: 'completed',
    resultUrl: poll2Body.resultUrl,
    cacheHit: true,
  });
  expect(modalCalls).toBe(3);

  // Subsequent /v1/tryon/jobs for same outfit returns immediate 200 cacheHit
  const cacheHitStart = await worker.fetch(
    await signedRequest('/v1/tryon/jobs', {
      requestId: crypto.randomUUID(),
      mannequinBucketId: bucket,
      photoProcessingConsent: true,
      garments: [asyncTop],
    }),
    env
  );
  expect(cacheHitStart.status).toBe(200);
  expect(await cacheHitStart.json()).toMatchObject({
    success: true,
    status: 'completed',
    cacheHit: true,
    resultUrl: poll2Body.resultUrl,
  });
  expect(modalCalls).toBe(3);
});
