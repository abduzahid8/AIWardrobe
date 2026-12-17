#!/usr/bin/env node
import crypto from 'node:crypto';
import fsSync from 'node:fs';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import dotenv from 'dotenv';

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(SCRIPT_DIR, '../..');
const BANK_DIR = path.join(SCRIPT_DIR, 'output', 'bank');
const ENV_FILE = path.join(ROOT, '.env.local');
const EXPECTED_BUCKET = 'aiwardrobe-mannequin-v2';
const PREFIX = 'mannequins/v1/';
const EXPECTED_BUCKET_COUNT = 216;
const WORKERS = 10;
const MAX_ATTEMPTS = 4;
const CACHE_CONTROL = 'public, max-age=31536000, immutable';
const SAMPLE_BUCKETS = [
  'm_h0_sh0_wt0_b0',
  'f_h1_sh0_wt1_b3',
  'm_h2_sh2_wt0_b2',
  'm_h1_sh2_wt2_b3',
  'f_h2_sh2_wt2_b3',
];

const FILES = [
  { local: 'front_rgb.png', remote: 'front_rgb.png', contentType: 'image/png' },
  { local: 'left34_rgb.png', remote: 'left34_rgb.png', contentType: 'image/png' },
  { local: 'right34_rgb.png', remote: 'right34_rgb.png', contentType: 'image/png' },
  { local: 'front_mask.png', remote: 'front_mask.png', contentType: 'image/png' },
  { local: 'front_dwpose.json', remote: 'dwpose.json', contentType: 'application/json' },
];

const EMPTY_SHA256 = crypto.createHash('sha256').update('').digest('hex');
const RETRYABLE_STATUS = new Set([408, 425, 429, 500, 502, 503, 504]);

function hashBuffer(buffer, algorithm, encoding = 'hex') {
  return crypto.createHash(algorithm).update(buffer).digest(encoding);
}

function encodeRfc3986(value) {
  return encodeURIComponent(value).replace(/[!'()*]/g, (character) =>
    `%${character.charCodeAt(0).toString(16).toUpperCase()}`
  );
}

function encodeObjectPath(bucket, key) {
  return `/${encodeRfc3986(bucket)}/${key.split('/').map(encodeRfc3986).join('/')}`;
}

function canonicalQuery(params) {
  return [...params.entries()]
    .map(([key, value]) => [encodeRfc3986(key), encodeRfc3986(value)])
    .sort(([aKey, aValue], [bKey, bValue]) => aKey.localeCompare(bKey) || aValue.localeCompare(bValue))
    .map(([key, value]) => `${key}=${value}`)
    .join('&');
}

function hmac(key, value, encoding) {
  return crypto.createHmac('sha256', key).update(value).digest(encoding);
}

function signRequest({ method, url, headers, payloadHash, accessKeyId, secretAccessKey, now = new Date() }) {
  const date = now.toISOString().replace(/[:-]|\.\d{3}/g, '');
  const shortDate = date.slice(0, 8);
  const host = url.host.toLowerCase();
  const normalizedHeaders = Object.fromEntries(
    Object.entries({ ...headers, host }).map(([key, value]) => [key.toLowerCase(), String(value).trim().replace(/\s+/g, ' ')])
  );
  const signedHeaderNames = Object.keys(normalizedHeaders).sort();
  const canonicalHeaders = signedHeaderNames
    .map((key) => `${key}:${normalizedHeaders[key]}\n`)
    .join('');
  const signedHeaders = signedHeaderNames.join(';');
  const query = canonicalQuery(url.searchParams);
  const canonicalRequest = [
    method,
    url.pathname,
    query,
    canonicalHeaders,
    signedHeaders,
    payloadHash,
  ].join('\n');
  const scope = `${shortDate}/auto/s3/aws4_request`;
  const stringToSign = [
    'AWS4-HMAC-SHA256',
    date,
    scope,
    hashBuffer(Buffer.from(canonicalRequest), 'sha256'),
  ].join('\n');
  const dateKey = hmac(`AWS4${secretAccessKey}`, shortDate);
  const regionKey = hmac(dateKey, 'auto');
  const serviceKey = hmac(regionKey, 's3');
  const signingKey = hmac(serviceKey, 'aws4_request');
  const signature = hmac(signingKey, stringToSign, 'hex');
  return {
    ...headers,
    'x-amz-date': date,
    'x-amz-content-sha256': payloadHash,
    Authorization: `AWS4-HMAC-SHA256 Credential=${accessKeyId}/${scope}, SignedHeaders=${signedHeaders}, Signature=${signature}`,
  };
}

export function isAllowedObjectKey(key) {
  if (key === `${PREFIX}manifest.json`) return true;
  const match = new RegExp(
    `^${PREFIX}([mf]_h[0-2]_sh[0-2]_wt[0-2]_b[0-3])/(front_rgb\\.png|left34_rgb\\.png|right34_rgb\\.png|front_mask\\.png|dwpose\\.json|meta\\.json)$`
  );
  return match.test(key) && !/(^|\/)(people|person_[^/]*)($|\/)/i.test(key);
}

function ensureAllowedKey(key) {
  if (!isAllowedObjectKey(key)) {
    throw new Error(`Refusing object outside the verified mannequin-bank allowlist: ${key}`);
  }
}

function insideDirectory(directory, filePath) {
  const relative = path.relative(directory, filePath);
  return relative !== '' && !relative.startsWith(`..${path.sep}`) && relative !== '..' && !path.isAbsolute(relative);
}

async function assertBankFile(bankRoot, bucketId, filename, manifestPath) {
  const expectedPath = path.join(bankRoot, bucketId, filename);
  const statedPath = manifestPath ? path.resolve(manifestPath) : expectedPath;
  if (statedPath !== expectedPath || !insideDirectory(bankRoot, statedPath)) {
    throw new Error(`Manifest file path is outside its expected bucket: ${bucketId}/${filename}`);
  }
  const bucketStat = await fs.lstat(path.dirname(expectedPath));
  const fileStat = await fs.lstat(expectedPath);
  if (bucketStat.isSymbolicLink() || !bucketStat.isDirectory() || fileStat.isSymbolicLink() || !fileStat.isFile()) {
    throw new Error(`Expected a regular bank file, not a symlink or special file: ${bucketId}/${filename}`);
  }
  const realPath = await fs.realpath(expectedPath);
  if (!insideDirectory(bankRoot, realPath)) {
    throw new Error(`Resolved file is outside the bank directory: ${bucketId}/${filename}`);
  }
  return expectedPath;
}

async function assertPngDimensions(filePath) {
  const header = Buffer.alloc(24);
  const handle = await fs.open(filePath, 'r');
  try {
    const { bytesRead } = await handle.read(header, 0, header.length, 0);
    if (
      bytesRead < header.length ||
      !header.subarray(0, 8).equals(Buffer.from([137, 80, 78, 71, 13, 10, 26, 10])) ||
      header.toString('ascii', 12, 16) !== 'IHDR' ||
      header.readUInt32BE(16) !== 768 ||
      header.readUInt32BE(20) !== 1024
    ) {
      throw new Error(`Refusing a non-768x1024 PNG bank render: ${path.basename(path.dirname(filePath))}/${path.basename(filePath)}`);
    }
  } finally {
    await handle.close();
  }
}

async function assertDwpPose(filePath, bucketId) {
  const pose = JSON.parse(await fs.readFile(filePath, 'utf8'));
  if (
    pose.schemaVersion !== 'dwpose-keypoints/v1' ||
    pose.bucketId !== bucketId ||
    pose.image?.width !== 768 ||
    pose.image?.height !== 1024 ||
    pose.visibleBodyKeypoints !== 18 ||
    !Array.isArray(pose.pose?.bodies?.candidate) ||
    pose.pose.bodies.candidate.length < 18
  ) {
    throw new Error(`Refusing invalid DWPose keypoints for bucket ${bucketId}`);
  }
}

async function fileObject(key, filePath, contentType) {
  ensureAllowedKey(key);
  const stat = await fs.stat(filePath);
  const digest = crypto.createHash('sha256');
  const md5 = crypto.createHash('md5');
  const stream = (await import('node:fs')).createReadStream(filePath);
  for await (const chunk of stream) {
    digest.update(chunk);
    md5.update(chunk);
  }
  const md5Sum = md5.digest();
  return {
    key,
    sourcePath: filePath,
    size: stat.size,
    sha256: digest.digest('hex'),
    md5Hex: md5Sum.toString('hex'),
    contentMd5: md5Sum.toString('base64'),
    contentType,
  };
}

function bufferObject(key, buffer, contentType) {
  ensureAllowedKey(key);
  return {
    key,
    body: buffer,
    size: buffer.length,
    sha256: hashBuffer(buffer, 'sha256'),
    md5Hex: hashBuffer(buffer, 'md5'),
    contentMd5: hashBuffer(buffer, 'md5', 'base64'),
    contentType,
  };
}

function publicBucketMetadata(bucket) {
  return {
    schemaVersion: 'mannequin-meta/v1',
    bucketId: bucket.bucketId,
    presentationProfile: bucket.gender,
    baseModel: 'mannequin_male.glb',
    renderSize: { width: 768, height: 1024 },
    deformation: bucket.deform,
    bounds: bucket.bounds,
    files: {
      front: 'front_rgb.png',
      left34: 'left34_rgb.png',
      right34: 'right34_rgb.png',
      semanticMask: 'front_mask.png',
      dwpose: 'dwpose.json',
    },
  };
}

export async function buildUploadPlan(bankDir = BANK_DIR) {
  const bankRoot = await fs.realpath(bankDir);
  const manifestPath = path.join(bankRoot, 'manifest.json');
  const manifestStat = await fs.lstat(manifestPath);
  if (!manifestStat.isFile() || manifestStat.isSymbolicLink()) {
    throw new Error('Bank manifest must be a regular file inside the bank directory');
  }
  const manifest = JSON.parse(await fs.readFile(manifestPath, 'utf8'));
  if (
    manifest.schemaVersion !== 'mannequin-bank/v1' ||
    manifest.complete !== true ||
    manifest.totalCanonicalBuckets !== EXPECTED_BUCKET_COUNT ||
    manifest.renderedBucketCount !== EXPECTED_BUCKET_COUNT ||
    !Array.isArray(manifest.buckets) ||
    manifest.buckets.length !== EXPECTED_BUCKET_COUNT
  ) {
    throw new Error(`Refusing incomplete or unexpected bank manifest; expected ${EXPECTED_BUCKET_COUNT} buckets`);
  }
  if (
    manifest.renderSize?.width !== 768 ||
    manifest.renderSize?.height !== 1024 ||
    manifest.renderSource !== 'assets/models/mannequin_male.glb, smoothly deformed by canonical body bucket'
  ) {
    throw new Error('Refusing a bank manifest with unexpected render provenance or dimensions');
  }

  const ids = new Set();
  const bucketDescriptors = [];
  const objects = [];
  for (const bucket of manifest.buckets) {
    const bucketId = bucket?.bucketId;
    if (
      !/^[mf]_h[0-2]_sh[0-2]_wt[0-2]_b[0-3]$/.test(bucketId || '') ||
      ids.has(bucketId) ||
      !['male', 'female'].includes(bucket.gender)
    ) {
      throw new Error(`Invalid or duplicate mannequin bucket ID in manifest: ${String(bucketId)}`);
    }
    ids.add(bucketId);
    const descriptor = { bucketId, profile: bucket.gender, deformation: bucket.deform, bounds: bucket.bounds };
    bucketDescriptors.push(descriptor);

    for (const file of FILES) {
      const sourcePath = await assertBankFile(bankRoot, bucketId, file.local, bucket[{
        'front_rgb.png': 'frontPath',
        'left34_rgb.png': 'leftPath',
        'right34_rgb.png': 'rightPath',
        'front_mask.png': 'maskPath',
        'front_dwpose.json': 'keypointsPath',
      }[file.local]]);
      if (file.contentType === 'image/png') await assertPngDimensions(sourcePath);
      if (file.local === 'front_dwpose.json') await assertDwpPose(sourcePath, bucketId);
      const key = `${PREFIX}${bucketId}/${file.remote}`;
      objects.push(await fileObject(key, sourcePath, file.contentType));
    }

    const metaKey = `${PREFIX}${bucketId}/meta.json`;
    const metaBody = Buffer.from(`${JSON.stringify(publicBucketMetadata(bucket), null, 2)}\n`);
    objects.push(bufferObject(metaKey, metaBody, 'application/json'));
  }
  if (ids.size !== EXPECTED_BUCKET_COUNT) throw new Error('Bank did not contain 216 unique canonical bucket IDs');

  const publicManifest = {
    schemaVersion: 'mannequin-bank/v1',
    generatedAt: manifest.generatedAt,
    totalCanonicalBuckets: EXPECTED_BUCKET_COUNT,
    renderedBucketCount: EXPECTED_BUCKET_COUNT,
    complete: true,
    renderSize: manifest.renderSize,
    renderSource: 'assets/models/mannequin_male.glb, smoothly deformed by canonical body bucket',
    poseKeypointSource: 'FASHN VTON v1.5 DWPose / YOLOX ONNX; Apache-2.0 components',
    buckets: bucketDescriptors.map((bucket) => ({
      ...bucket,
      objects: objects
        .filter((object) => object.key.startsWith(`${PREFIX}${bucket.bucketId}/`))
        .map(({ key, size, sha256, contentType }) => ({
          key,
          size,
          sha256,
          contentType,
        })),
    })),
  };
  const manifestKey = `${PREFIX}manifest.json`;
  objects.push(bufferObject(manifestKey, Buffer.from(`${JSON.stringify(publicManifest, null, 2)}\n`), 'application/json'));

  for (const object of objects) ensureAllowedKey(object.key);
  if (objects.length !== EXPECTED_BUCKET_COUNT * 6 + 1) {
    throw new Error(`Unexpected upload plan size: ${objects.length} objects`);
  }
  return objects;
}

export function remoteObjectMatches(remote, object) {
  const etag = String(remote?.etag || '').replace(/^"|"$/g, '').toLowerCase();
  const remoteSha256 = String(remote?.sha256 || '').trim().toLowerCase();
  return etag === object.md5Hex.toLowerCase() || remoteSha256 === object.sha256.toLowerCase();
}

function decodeXmlText(value) {
  return value
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&apos;/g, "'");
}

function parseListResponse(xml) {
  const keys = [...xml.matchAll(/<Key>([\s\S]*?)<\/Key>/g)].map((match) => {
    const encoded = decodeXmlText(match[1]);
    try {
      return decodeURIComponent(encoded);
    } catch {
      throw new Error('R2 returned an invalid object key encoding');
    }
  });
  const truncated = /<IsTruncated>true<\/IsTruncated>/i.test(xml);
  const tokenMatch = xml.match(/<NextContinuationToken>([\s\S]*?)<\/NextContinuationToken>/);
  return { keys, truncated, continuationToken: tokenMatch ? decodeXmlText(tokenMatch[1]) : null };
}

export class R2Client {
  constructor({ endpoint, bucket, accessKeyId, secretAccessKey, fetchImpl = globalThis.fetch, now = () => new Date() }) {
    const parsedEndpoint = new URL(endpoint);
    if (parsedEndpoint.protocol !== 'https:' || parsedEndpoint.username || parsedEndpoint.password || parsedEndpoint.pathname !== '/' || parsedEndpoint.search || parsedEndpoint.hash) {
      throw new Error('R2_ENDPOINT must be a credential-free HTTPS S3 endpoint without a path or query');
    }
    this.endpoint = parsedEndpoint;
    this.bucket = bucket;
    this.accessKeyId = accessKeyId;
    this.secretAccessKey = secretAccessKey;
    this.fetchImpl = fetchImpl;
    this.now = now;
  }

  async request(method, key, { body = Buffer.alloc(0), headers = {}, query = '' } = {}) {
    const objectPath = encodeObjectPath(this.bucket, key || '').replace(/\/$/, '');
    const url = new URL(`${this.endpoint.origin}${objectPath}${query ? `?${query}` : ''}`);
    const payloadHash = hashBuffer(body, 'sha256');
    const signedHeaders = signRequest({
      method,
      url,
      headers,
      payloadHash,
      accessKeyId: this.accessKeyId,
      secretAccessKey: this.secretAccessKey,
      now: this.now(),
    });
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 60_000);
    try {
      return await this.fetchImpl(url, {
        method,
        headers: signedHeaders,
        body: method === 'PUT' ? body : undefined,
        signal: controller.signal,
      });
    } finally {
      clearTimeout(timeout);
    }
  }

  async retryRequest(method, key, options) {
    let lastError;
    for (let attempt = 0; attempt < MAX_ATTEMPTS; attempt += 1) {
      let response;
      try {
        response = await this.request(method, key, options);
      } catch (error) {
        lastError = error;
      }
      if (response && !(RETRYABLE_STATUS.has(response.status))) return response;
      if (response) {
        await response.body?.cancel().catch(() => {});
        lastError = new Error(`Transient R2 HTTP ${response.status}`);
      }
      if (attempt + 1 < MAX_ATTEMPTS) {
        await new Promise((resolve) => setTimeout(resolve, Math.min(250 * 2 ** attempt, 2000)));
      }
    }
    throw new Error(`R2 ${method} failed after ${MAX_ATTEMPTS} attempts: ${lastError?.message || 'transient failure'}`);
  }

  async listObjects(prefix) {
    const keys = [];
    let continuationToken = null;
    do {
      const params = new URLSearchParams({ 'list-type': '2', 'encoding-type': 'url', prefix });
      if (continuationToken) params.set('continuation-token', continuationToken);
      const response = await this.retryRequest('GET', '', { query: canonicalQuery(params) });
      if (!response.ok) throw new Error(`R2 list failed with HTTP ${response.status}`);
      const page = parseListResponse(await response.text());
      keys.push(...page.keys);
      continuationToken = page.truncated ? page.continuationToken : null;
      if (page.truncated && !continuationToken) throw new Error('R2 list is truncated without a continuation token');
    } while (continuationToken);
    return keys;
  }

  async headObject(key) {
    const response = await this.retryRequest('HEAD', key);
    if (response.status === 404) return null;
    if (!response.ok) throw new Error(`R2 HEAD failed for an allowlisted object (HTTP ${response.status})`);
    return {
      etag: response.headers.get('etag'),
      sha256: response.headers.get('x-amz-meta-sha256'),
    };
  }

  async putObject(object, body) {
    const response = await this.retryRequest('PUT', object.key, {
      body,
      headers: {
        'cache-control': CACHE_CONTROL,
        'content-md5': object.contentMd5,
        'content-type': object.contentType,
        'x-amz-meta-sha256': object.sha256,
      },
    });
    if (!response.ok) throw new Error(`R2 PUT failed for an allowlisted object (HTTP ${response.status})`);
  }

  async getObject(key) {
    const response = await this.retryRequest('GET', key);
    if (!response.ok) throw new Error(`R2 GET failed for an allowlisted object (HTTP ${response.status})`);
    return Buffer.from(await response.arrayBuffer());
  }
}

async function readObjectBody(object) {
  return object.body || fs.readFile(object.sourcePath);
}

async function mapConcurrent(items, concurrency, callback) {
  let next = 0;
  const workers = Array.from({ length: Math.min(concurrency, items.length) }, async () => {
    while (true) {
      const index = next;
      next += 1;
      if (index >= items.length) return;
      await callback(items[index]);
    }
  });
  await Promise.all(workers);
}

function assertExactRemoteKeys(remoteKeys, planKeys) {
  const expected = new Set(planKeys);
  const unexpected = remoteKeys.filter((key) => !expected.has(key));
  if (unexpected.length) {
    throw new Error(`R2 prefix contains ${unexpected.length} unexpected object(s); refusing to overwrite or delete them`);
  }
}

export async function verifySampleObjects(plan, client) {
  const byKey = new Map(plan.map((object) => [object.key, object]));
  const verified = [];
  for (const bucketId of SAMPLE_BUCKETS) {
    const key = `${PREFIX}${bucketId}/front_rgb.png`;
    const expected = byKey.get(key);
    if (!expected) throw new Error(`Verification sample is missing from plan: ${bucketId}`);
    const remote = await client.headObject(key);
    if (!remote || !remoteObjectMatches(remote, expected)) {
      throw new Error(`R2 HEAD checksum did not match for verification sample ${bucketId}`);
    }
    const body = await client.getObject(key);
    if (hashBuffer(body, 'sha256') !== expected.sha256) {
      throw new Error(`R2 SHA-256 round-trip mismatch for verification sample ${bucketId}`);
    }
    verified.push({ bucketId, key, size: body.length, sha256: expected.sha256 });
  }
  return verified;
}

export async function runUpload({ plan, dryRun = false, client, concurrency = WORKERS }) {
  for (const object of plan) ensureAllowedKey(object.key);
  const totalBytes = plan.reduce((sum, object) => sum + object.size, 0);
  if (dryRun) return { objectCount: plan.length, totalBytes, uploadedObjects: 0, uploadedBytes: 0, skippedObjects: 0 };
  if (!client) throw new Error('R2 client is required for a live upload');
  const keys = plan.map(({ key }) => key);
  const initialKeys = await client.listObjects(PREFIX);
  assertExactRemoteKeys(initialKeys, keys);
  let uploadedObjects = 0;
  let uploadedBytes = 0;
  let skippedObjects = 0;
  await mapConcurrent(plan, concurrency, async (object) => {
    const remote = await client.headObject(object.key);
    if (remote && remoteObjectMatches(remote, object)) {
      skippedObjects += 1;
      return;
    }
    const body = await readObjectBody(object);
    if (body.length !== object.size || hashBuffer(body, 'sha256') !== object.sha256 || hashBuffer(body, 'md5') !== object.md5Hex) {
      throw new Error(`Local object changed after checksum planning: ${object.key}`);
    }
    await client.putObject(object, body);
    uploadedObjects += 1;
    uploadedBytes += body.length;
  });
  const finalKeys = await client.listObjects(PREFIX);
  assertExactRemoteKeys(finalKeys, keys);
  if (finalKeys.length !== plan.length) {
    throw new Error(`R2 object count mismatch: expected ${plan.length}, found ${finalKeys.length}`);
  }
  const verifiedSamples = await verifySampleObjects(plan, client);
  return {
    objectCount: finalKeys.length,
    totalBytes,
    uploadedObjects,
    uploadedBytes,
    skippedObjects,
    verifiedSamples,
  };
}

export function loadR2Config(env = process.env, envFile = ENV_FILE) {
  let fileVars = {};
  try {
    fileVars = dotenv.parse(requireEnvFile(envFile));
  } catch (error) {
    if (error.code !== 'ENOENT') throw error;
  }
  const value = (key) => env[key] || fileVars[key];
  const config = {
    endpoint: value('R2_ENDPOINT'),
    bucket: value('R2_BUCKET_NAME'),
    accessKeyId: value('R2_ACCESS_KEY_ID'),
    secretAccessKey: value('R2_SECRET_ACCESS_KEY'),
  };
  if (config.bucket && config.bucket !== EXPECTED_BUCKET) {
    throw new Error(`R2_BUCKET_NAME must be ${EXPECTED_BUCKET}`);
  }
  return config;
}

function requireEnvFile(filePath) {
  return fsSync.readFileSync(filePath);
}

function parseArgs(argv) {
  const unknown = argv.filter((arg) => arg !== '--dry-run');
  if (unknown.length) throw new Error(`Unknown argument: ${unknown[0]}`);
  return { dryRun: argv.includes('--dry-run') };
}

async function main(argv = process.argv.slice(2)) {
  const { dryRun } = parseArgs(argv);
  const config = loadR2Config();
  const plan = await buildUploadPlan();
  const totalBytes = plan.reduce((sum, object) => sum + object.size, 0);
  if (dryRun) {
    console.log(`Dry run: ${plan.length} allowlisted objects, ${totalBytes} bytes, target bucket ${EXPECTED_BUCKET}.`);
    return;
  }
  const missing = ['endpoint', 'bucket', 'accessKeyId', 'secretAccessKey'].filter((key) => !config[key]);
  if (missing.length) {
    throw new Error(`Missing R2 configuration value(s) in environment or .env.local: ${missing.join(', ')}`);
  }
  const client = new R2Client(config);
  const result = await runUpload({ plan, client });
  console.log(
    `Verified ${result.objectCount} R2 objects in ${EXPECTED_BUCKET}; uploaded ${result.uploadedObjects} objects (${result.uploadedBytes} bytes), skipped ${result.skippedObjects} checksum-matching objects.`
  );
  for (const sample of result.verifiedSamples) {
    console.log(`SHA-256 verified ${sample.bucketId}: ${sample.sha256}`);
  }
}

const isDirectExecution = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isDirectExecution) {
  main().catch((error) => {
    console.error(`R2 mannequin-bank upload failed: ${error.message}`);
    process.exitCode = 1;
  });
}
