import test from 'node:test';
import assert from 'node:assert/strict';
import sharp from 'sharp';
import {
  getR2ConfigFromEnv,
  optimizeCatalogImageJpeg,
  r2DeleteObject,
  r2HeadObject,
  r2PutObject,
  signR2Request,
} from '../r2-storage.mjs';

test('getR2ConfigFromEnv detects complete vs incomplete config', () => {
  const empty = getR2ConfigFromEnv({});
  assert.equal(empty.configured, false);

  const full = getR2ConfigFromEnv({
    R2_ENDPOINT: 'https://acc.r2.cloudflarestorage.com/',
    R2_BUCKET: 'aiwardrobe-catalog',
    R2_ACCESS_KEY_ID: 'key123',
    R2_SECRET_ACCESS_KEY: 'sec456',
    R2_PUBLIC_URL: 'https://pub-123.r2.dev/',
  });
  assert.equal(full.configured, true);
  assert.equal(full.endpoint, 'https://acc.r2.cloudflarestorage.com');
  assert.equal(full.publicUrl, 'https://pub-123.r2.dev');
});

test('signR2Request produces deterministic AWS4-HMAC-SHA256 authorization header', () => {
  const signed = signR2Request({
    method: 'PUT',
    endpoint: 'https://acc.r2.cloudflarestorage.com',
    bucket: 'aiwardrobe-catalog',
    key: 'brands/loro-piana/item 1.jpg',
    accessKeyId: 'AKIAEXAMPLE',
    secretAccessKey: 'SECRETEXAMPLE',
    body: Buffer.from('jpeg-bytes'),
    contentType: 'image/jpeg',
    now: new Date('2026-12-05T12:00:00.000Z'),
  });
  assert.equal(
    signed.url,
    'https://acc.r2.cloudflarestorage.com/aiwardrobe-catalog/brands/loro-piana/item%201.jpg'
  );
  assert.match(
    signed.headers.authorization,
    /^AWS4-HMAC-SHA256 Credential=AKIAEXAMPLE\/20261205\/auto\/s3\/aws4_request, SignedHeaders=content-type;host;x-amz-content-sha256;x-amz-date, Signature=[a-f0-9]{64}$/
  );
});

test('optimizeCatalogImageJpeg converts PNG to bounded JPEG buffer', async () => {
  const png = await sharp({
    create: { width: 1200, height: 1200, channels: 3, background: { r: 200, g: 210, b: 220 } },
  })
    .png()
    .toBuffer();
  const out = await optimizeCatalogImageJpeg(png, { maxDimension: 800, quality: 78 });
  assert.equal(out.contentType, 'image/jpeg');
  assert.ok(out.bytes > 0);
  assert.match(out.sha256, /^[a-f0-9]{64}$/);
  const meta = await sharp(out.buffer).metadata();
  assert.equal(meta.format, 'jpeg');
  assert.equal(meta.width, 800);
});

test('r2PutObject and r2DeleteObject call signed S3 URLs and return publicUrl', async () => {
  const calls = [];
  const fakeFetch = async (url, init) => {
    calls.push({ url, method: init.method });
    return new Response('', { status: 200 });
  };
  const cfg = {
    configured: true,
    endpoint: 'https://acc.r2.cloudflarestorage.com',
    bucket: 'aiwardrobe-catalog',
    accessKeyId: 'key',
    secretAccessKey: 'sec',
    publicUrl: 'https://pub-123.r2.dev',
  };
  const put = await r2PutObject('test/img.jpg', Buffer.from('abc'), { config: cfg, fetchImpl: fakeFetch });
  assert.equal(put.ok, true);
  assert.equal(put.publicUrl, 'https://pub-123.r2.dev/test/img.jpg');

  const del = await r2DeleteObject('test/img.jpg', { config: cfg, fetchImpl: fakeFetch });
  assert.equal(del.ok, true);
  assert.equal(calls.length, 2);
  assert.equal(calls[0].method, 'PUT');
  assert.equal(calls[1].method, 'DELETE');
});

test('r2HeadObject returns exists=true with etag/contentLength on 200 and exists=false on 404', async () => {
  const cfg = {
    configured: true,
    endpoint: 'https://acc.r2.cloudflarestorage.com',
    bucket: 'aiwardrobe-catalog',
    accessKeyId: 'key',
    secretAccessKey: 'sec',
    publicUrl: 'https://pub-123.r2.dev',
  };

  const found = await r2HeadObject('catalog/item.jpg', {
    config: cfg,
    fetchImpl: async (_url, init) => {
      assert.equal(init.method, 'HEAD');
      return new Response('', {
        status: 200,
        headers: { etag: '"abc123"', 'content-length': '4096' },
      });
    },
  });
  assert.equal(found.exists, true);
  assert.equal(found.etag, '"abc123"');
  assert.equal(found.contentLength, 4096);
  assert.equal(found.publicUrl, 'https://pub-123.r2.dev/catalog/item.jpg');

  const missing = await r2HeadObject('catalog/missing.jpg', {
    config: cfg,
    fetchImpl: async () => new Response('', { status: 404 }),
  });
  assert.equal(missing.exists, false);
  assert.equal(missing.contentLength, null);
});
