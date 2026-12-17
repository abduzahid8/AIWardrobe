// Run from the repo root. Real authorization, local CPU derivation, deployed Worker + Modal.
// The temporary account owns no personal photos. Only the bucket ID and SKU IDs leave Node.
import { createHash, randomUUID } from 'node:crypto';
import { once } from 'node:events';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { createClient } from '@supabase/supabase-js';
import express from 'express';
import sharp from 'sharp';

const env = process.env;
env.SUPABASE_URL = env.EXPO_PUBLIC_SUPABASE_URL;
env.SUPABASE_SERVICE_ROLE_KEY = env.SUPABASE_SERVICE_KEY;
env.CLOUDFLARE_TRYON_PROXY_SECRET = env.API_PROXY_SHARED_SECRET;
if (
  !env.CLOUDFLARE_TRYON_URL ||
  !env.CLOUDFLARE_TRYON_PROXY_SECRET ||
  !env.SUPABASE_SERVICE_KEY ||
  !env.EXPO_PUBLIC_SUPABASE_ANON_KEY
)
  throw Error('Missing smoke environment');
const { default: routes } = await import('../routes/mannequinTryon.js');
const dataset = 'scripts/mannequin-eval/dataset';
const output =
  'scripts/mannequin-3d/output/tryon' + (process.argv.includes('--alternate') ? '-alternate' : '');
const { people } = JSON.parse(await readFile(dataset + '/manifest.json', 'utf8'));
const admin = createClient(env.SUPABASE_URL, env.SUPABASE_SERVICE_KEY, {
  auth: { persistSession: false, autoRefreshToken: false },
});
const client = createClient(env.SUPABASE_URL, env.EXPO_PUBLIC_SUPABASE_ANON_KEY, {
  auth: { persistSession: false, autoRefreshToken: false },
});
const app = express()
  .use(express.json({ limit: '20mb' }))
  .use(routes);
const server = app.listen(0, '127.0.0.1');
await once(server, 'listening');
const base = 'http://127.0.0.1:' + server.address().port;
const email = 'readiness-' + randomUUID() + '@aiwardrobe.club';
const password = randomUUID() + 'Aa9!';
const report = [];
let owner;
try {
  const created = await admin.auth.admin.createUser({
    email,
    password,
    email_confirm: true,
    user_metadata: {
      username: 'tryon_' + randomUUID().replaceAll('-', '').slice(0, 16),
      readiness_test: true,
    },
  });
  if (created.error) throw Error('Cannot create test fixture: ' + created.error.code);
  owner = created.data.user.id;
  const login = await client.auth.signInWithPassword({ email, password });
  if (login.error) throw Error('Test sign-in failed');
  const trial = await client
    .from('profiles')
    .update({ trial_started_at: new Date().toISOString() })
    .eq('id', owner)
    .select('id')
    .single();
  if (trial.error) throw Error('Test trial setup failed: ' + trial.error.code);
  const authorization = 'Bearer ' + login.data.session.access_token;
  async function post(path, payload) {
    const t0 = performance.now();
    const response = await fetch(base + path, {
      method: 'POST',
      headers: { authorization, 'content-type': 'application/json' },
      body: JSON.stringify(payload),
      redirect: 'error',
      signal: AbortSignal.timeout(935000),
    });
    const data = await response.json();
    if (!response.ok) throw Error(path + ' HTTP ' + response.status + ' ' + (data.code || 'failed'));
    return { ...data, wallMs: Math.round(performance.now() - t0) };
  }
  async function media(url, type, recording) {
    if (new URL(url).origin !== new URL(env.CLOUDFLARE_TRYON_URL).origin) throw Error('Unexpected origin');
    const response = await fetch(url, {
      headers: { authorization, ...(recording ? { 'cache-control': 'no-cache' } : {}) },
      redirect: 'error',
    });
    if (recording) {
      const value = response.headers.get('server-timing')?.match(/r2;dur=(\d+)/);
      if (!value) throw Error('No direct R2 read telemetry');
      recording.push(Number(value[1]));
    }
    if (!response.ok || response.headers.get('content-type') !== type)
      throw Error('Media HTTP ' + response.status);
    return Buffer.from(await response.arrayBuffer());
  }
  await mkdir(output, { recursive: true, mode: 0o700 });
  for (const id of ['person_01_slim_m', 'person_08_curvy_f2', 'person_09_endo_m1']) {
    const subject = people.find((p) => p.id === id);
    const bytes = await readFile(dataset + '/people/' + subject.filename);
    if (
      !/\bCC0\b|\bCC BY(?:-SA)?(?:\s|$)/i.test(subject.license) ||
      createHash('sha256').update(bytes).digest('hex') !== subject.sha256
    )
      throw Error('Invalid dataset entry');
    const { bodySpec } = await post('/api/mannequin/derive', {
      photoBase64: bytes.toString('base64'),
      genderModel: subject.expectedGenderPresentation,
      photoProcessingConsent: true,
    });
    bytes.fill(0);
    if (bodySpec.retainSourcePhoto !== false) throw Error('Retention invariant failed');
    const mannequinBucketId = bodySpec.mannequinBucketId;
    console.log(id, mannequinBucketId);
    const views = await post('/api/mannequin/resolve', { mannequinBucketId });
    const front = await media(views.frontUrl, 'image/png');
    const ids = process.argv.includes('--alternate')
      ? ['basic_white_trousers', 'basic_polo_navy']
      : ['basic_brown_pants', 'basic_white_tshirt'];
    const garments = ids.map((id, i) => ({
      id,
      slot: i ? 'top' : 'bottom',
      source: 'catalog',
      imageUri: 'asset://' + id,
    }));
    const render = () =>
      post('/api/tryon/render', {
        mannequinBucketId,
        garments,
        requestId: randomUUID(),
        photoProcessingConsent: true,
      });
    const first = await render();
    // Measure both the R2-backed render route and raw warm R2 reads.
    // Explicit revalidation bypasses the edge copy but preserves all auth checks.
    const repeat = await render();
    if (!repeat.cacheHit || first.resultUrl !== repeat.resultUrl || repeat.telemetry.chargedCents !== 0)
      throw Error('Repeat lookup mismatch');
    const originReads = [];
    const webp = await media(first.resultUrl, 'image/webp', originReads);
    for (let i = 0; i < 3; i++) {
      const check = await media(first.resultUrl, 'image/webp', originReads);
      if (!check.equals(webp)) throw Error('Raw R2 contents changed');
    }
    const medianRawWarmMs = originReads.slice(1).sort((a, b) => a - b)[1];
    const warm = await render();
    if (!warm.cacheHit || first.resultUrl !== warm.resultUrl || warm.telemetry.chargedCents !== 0)
      throw Error('Cache mismatch');
    await writeFile(output + '/' + id + '.webp', webp);
    const pair = await Promise.all(
      [front, webp].map(async (image, i) => ({
        input: await sharp(image).resize(384, 512, { fit: 'contain' }).png().toBuffer(),
        left: i * 384,
        top: 0,
      }))
    );
    await sharp({ create: { width: 768, height: 512, channels: 3, background: 'white' } })
      .composite(pair)
      .png()
      .toFile(output + '/' + id + '.png');
    const row = {
      id,
      mannequinBucketId,
      ids,
      originReads,
      medianRawWarmMs,
      firstHit: first.cacheHit,
      firstMs: first.wallMs,
      firstLookupMs: first.telemetry.cacheLookupMs,
      firstTier: first.telemetry.cacheTier,
      repeatMs: repeat.telemetry.cacheLookupMs,
      repeatTier: repeat.telemetry.cacheTier,
      passes: first.telemetry.passes,
      inferenceMs: first.telemetry.totalMs,
      estimatedCents: first.telemetry.chargedCents,
      cacheLookupMs: warm.telemetry.cacheLookupMs,
      cacheTier: warm.telemetry.cacheTier,
      cachePathMs: warm.telemetry.totalMs,
      warmWallMs: warm.wallMs,
    };
    console.log(JSON.stringify(row));
    report.push(row);
    await writeFile(output + '/results.json', JSON.stringify(report, null, 2));
  }
  if (report.some((row) => !(row.repeatMs < 50 && row.cacheLookupMs < 50 && row.medianRawWarmMs < 50))) {
    console.warn('Warm cache lookup target missed');
    process.exitCode = 2;
  }
} finally {
  server.close();
  if (owner) {
    const cleanup = await admin.auth.admin.deleteUser(owner);
    if (cleanup.error) throw Error('Temporary account cleanup failed: ' + cleanup.error.code);
    console.log('Temporary trial account deleted');
  }
}
