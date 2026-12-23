import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import sharp from 'sharp';
import {productPhotoSourceHash,verifiedCatalogPhotoCache,
  resolveCatalogCachedPhoto} from './catalog_photo_cache.mjs';
import {
  resolveCloudVisualAsset,
  clearWarmProductPhotoCacheForTests,
  warmProductPhotoCacheStats,
  WARM_PRODUCT_PHOTO_CACHE,
  WARM_PRODUCT_PHOTO_TTL_MS,
  WARM_PRODUCT_PHOTO_MAX_ENTRIES,
  WARM_PRODUCT_PHOTO_MAX_BYTES,
} from './cloud_handler.mjs';

const now=Date.parse('2026-11-17T16:00:00Z');
const original={id:'zara-uz-548984761',
  imageUrl:'https://static.zara.net/assets/public/source/123-f1.jpg'};
const raw=Buffer.concat([Buffer.from([0xff,0xd8,0xff,0xe0]),
  Buffer.alloc(150,0x3f),Buffer.from([0xff,0xd9])]);
const hash=createHash('sha256').update(raw).digest('hex');
const sourceHash=productPhotoSourceHash(original.id,original.imageUrl);
const record={
  product_id:original.id,source_image_url:original.imageUrl,
  source_hash:sourceHash,status:'ready',storage_bucket:'shop-catalog',
  storage_path:'licensed-stylist6/'+hash.slice(0,2)+'/'+hash+'.jpg',
  image_sha256:hash,media_type:'image/jpeg',rights_basis:'merchant_contract',
  rights_reference:'contract-verified-20261117-001',
  cache_hosting_granted:true,external_ai_inference_granted:true,
  rights_granted_at:new Date(now-86400000).toISOString(),
  last_verified_at:new Date(now-86400000).toISOString(),
  rights_expires_at:null,
};
const supabaseOrigin='https://sxzdnsondpdofvupohhd.supabase.co';
const opts={supabaseOrigin,now};
test('source hash is deterministic for current product + URL, not a loose filename',()=>{
  assert.match(sourceHash,/^[0-9a-f]{64}$/);
  assert.notEqual(sourceHash,productPhotoSourceHash(original.id,original.imageUrl+'?changed'));
  assert.equal(productPhotoSourceHash('x','http://vendor.example/x'),null);
  assert.equal(productPhotoSourceHash('../etc','https://vendor.example/a'),null);
  assert.equal(productPhotoSourceHash('abc','https://user@vendor.example/a'),null);
});
test('only explicit licenced current-source approved first-party image can be resolved',()=>{
  const value=verifiedCatalogPhotoCache(original,record,opts);
  assert.ok(value);
  assert.match(value.cachedUrl,/^https:\/\/sxzdnsondpdofvupohhd\.supabase\.co\/storage\/v1\/object\/public\/shop-catalog\/licensed-stylist6\//);
  for(const [field,value] of [
    ['product_id','OTHER_SKU'],['source_image_url','https://vendor.example/other'],
    ['source_hash','0'.repeat(64)],['status','pending'],
    ['cache_hosting_granted',false],['external_ai_inference_granted',false],
    ['rights_basis','unknown'],['rights_reference',''],['storage_bucket','private'],
    ['storage_path','../user_uploads/secret.jpg'],['image_sha256','bad'],
    ['media_type','image/png'],['last_verified_at','2025-11-17T00:00:00Z'],
    ['rights_expires_at','2026-11-01T00:00:00Z'],
  ]){
    assert.equal(verifiedCatalogPhotoCache(original,{...record,[field]:value},opts),null,
      field+' must fail closed');
  }
  assert.equal(verifiedCatalogPhotoCache({...original,imageUrl:original.imageUrl+'?v=2'},
    record,opts),null,'image source drift invalidates cached source');
  assert.equal(verifiedCatalogPhotoCache(original,record,{
    supabaseOrigin:'https://attacker.example',now}),null);
});
test('exact downloaded bytes hash is revalidated before transmitting to AI',async()=>{
  let requested='',originalCalls=0;
  const output=await resolveCatalogCachedPhoto({
    item:original,record,supabaseOrigin,now,
    originalResolver:async()=>{originalCalls++;throw Error('unexpected original');},
    decodeImage:async bytes=>bytes,
    fetchImpl:async url=>{
      requested=url;
      return new Response(raw,{headers:{'Content-Type':'image/jpeg'}});
    },
  });
  assert.ok(requested.includes('/licensed-stylist6/'));
  assert.equal(originalCalls,0);
  assert.deepEqual(output.bytes,raw);
  assert.equal(output.sha256,hash);
});
test('tampered bytes or revoked permissions safely fall back to original source, NEVER fake approval',async()=>{
  let fallbacks=0;
  const originalResolver=async item=>{
    fallbacks++;
    assert.equal(item.imageUrl,original.imageUrl);
    return {bytes:raw,original:true};
  };
  const tampered=Buffer.from(raw);tampered[10]^=0x20;
  const a=await resolveCatalogCachedPhoto({
    item:original,record,supabaseOrigin,now,originalResolver,
    decodeImage:async bytes=>bytes,
    fetchImpl:async()=>new Response(tampered),
  });
  assert.equal(a.original,true);
  const b=await resolveCatalogCachedPhoto({
    item:original,record:{...record,rights_basis:'unreviewed'},supabaseOrigin,now,
    originalResolver,decodeImage:async bytes=>bytes,
    fetchImpl:async()=>{throw Error('no fetch allowed');},
  });
  assert.equal(b.original,true);
  assert.equal(fallbacks,2);
});
test('oversized or non-JPEG content never serves stale cached product',async()=>{
  let fallbacks=0;
  for(const data of [Buffer.alloc(600000,0xff),Buffer.alloc(150,0xaa)]){
    const answer=await resolveCatalogCachedPhoto({
      item:original,record,supabaseOrigin,now,
      originalResolver:async()=>{fallbacks++;return {fallback:true}},
      decodeImage:async x=>x,fetchImpl:async()=>new Response(data),
    });
    assert.equal(answer.fallback,true);
  }
  assert.equal(fallbacks,2);
});

async function makeValidJpeg(fill = 120) {
  const width = 256, height = 256;
  const pixels = Buffer.alloc(width * height * 3);
  for (let i = 0; i < pixels.length; i += 3) {
    const p = (i / 3) | 0;
    pixels[i] = (fill + (p * 37) % 113) & 0xff;
    pixels[i + 1] = (fill + (p * 73) % 97) & 0xff;
    pixels[i + 2] = (fill + (p * 131) % 89) & 0xff;
  }
  return sharp(pixels, { raw: { width, height, channels: 3 } }).jpeg({ quality: 85 }).toBuffer();
}

test('warm-instance photo cache hits across requests, expires after TTL, and isolates via clearWarmProductPhotoCacheForTests', async (t) => {
  clearWarmProductPhotoCacheForTests();
  t.after(() => clearWarmProductPhotoCacheForTests());

  assert.equal(WARM_PRODUCT_PHOTO_TTL_MS, 15 * 60 * 1000);
  assert.equal(WARM_PRODUCT_PHOTO_MAX_ENTRIES, 256);
  assert.equal(WARM_PRODUCT_PHOTO_MAX_BYTES, 48 * 1024 * 1024);

  const jpegBytes = await makeValidJpeg(90);
  let fetches = 0;
  const fetchImpl = async () => {
    fetches += 1;
    return new Response(jpegBytes, { status: 200, headers: { 'Content-Type': 'image/jpeg' } });
  };
  const product = { id: 'barbour-1', imageUrl: 'https://www.barbour.com/images/jacket-1.jpg' };
  const t0 = Date.parse('2026-12-23T12:00:00Z');

  // Miss -> fetches once & populates warm cache
  const first = await resolveCloudVisualAsset(product, {
    photoCache: new Map(),
    fetchImpl,
    warmCacheOptions: { now: t0 },
  });
  assert.equal(fetches, 1);
  assert.ok(Buffer.isBuffer(first.bytes) && first.bytes.length > 128);
  assert.equal(warmProductPhotoCacheStats().entries, 1);

  // Separate request Map within 15 min -> warm cache hit, 0 network calls
  const second = await resolveCloudVisualAsset(product, {
    photoCache: new Map(),
    fetchImpl,
    warmCacheOptions: { now: t0 + 10 * 60 * 1000 },
  });
  assert.equal(fetches, 1, 'warm cache must avoid second CDN fetch');
  assert.equal(second.sha256, first.sha256);

  // After TTL expires -> re-fetches cleanly
  const third = await resolveCloudVisualAsset(product, {
    photoCache: new Map(),
    fetchImpl,
    warmCacheOptions: { now: t0 + WARM_PRODUCT_PHOTO_TTL_MS + 1 },
  });
  assert.equal(fetches, 2, 'expired warm cache entry must re-fetch');
  assert.equal(third.sha256, first.sha256);

  // Explicit clear isolates state
  clearWarmProductPhotoCacheForTests();
  assert.equal(WARM_PRODUCT_PHOTO_CACHE.size, 0);
  assert.equal(warmProductPhotoCacheStats().bytes, 0);
});

test('warm-instance photo cache enforces LRU maxEntries and maxBytes eviction', async (t) => {
  clearWarmProductPhotoCacheForTests();
  t.after(() => clearWarmProductPhotoCacheForTests());

  const imgA = await makeValidJpeg(40);
  const imgB = await makeValidJpeg(120);
  const imgC = await makeValidJpeg(200);
  const byUrl = new Map([
    ['https://static.zara.net/warm-a.jpg', imgA],
    ['https://static.zara.net/warm-b.jpg', imgB],
    ['https://static.zara.net/warm-c.jpg', imgC],
  ]);
  const calls = [];
  const fetchImpl = async (url) => {
    calls.push(String(url));
    return new Response(byUrl.get(String(url)), { status: 200, headers: { 'Content-Type': 'image/jpeg' } });
  };
  const t0 = Date.parse('2026-12-23T12:00:00Z');
  const opts = { now: t0, maxEntries: 2, maxBytes: 48 * 1024 * 1024 };

  await resolveCloudVisualAsset({ id: 'a', imageUrl: 'https://static.zara.net/warm-a.jpg' }, { fetchImpl, warmCacheOptions: opts });
  await resolveCloudVisualAsset({ id: 'b', imageUrl: 'https://static.zara.net/warm-b.jpg' }, { fetchImpl, warmCacheOptions: opts });
  // Touch A so B becomes least recently used
  await resolveCloudVisualAsset({ id: 'a', imageUrl: 'https://static.zara.net/warm-a.jpg' }, { fetchImpl, warmCacheOptions: opts });
  // Insert C -> evicts B, keeps A and C
  await resolveCloudVisualAsset({ id: 'c', imageUrl: 'https://static.zara.net/warm-c.jpg' }, { fetchImpl, warmCacheOptions: opts });

  assert.equal(WARM_PRODUCT_PHOTO_CACHE.size, 2);
  assert.ok(WARM_PRODUCT_PHOTO_CACHE.has('https://static.zara.net/warm-a.jpg'));
  assert.ok(!WARM_PRODUCT_PHOTO_CACHE.has('https://static.zara.net/warm-b.jpg'));
  assert.ok(WARM_PRODUCT_PHOTO_CACHE.has('https://static.zara.net/warm-c.jpg'));
  assert.deepEqual(calls, [
    'https://static.zara.net/warm-a.jpg',
    'https://static.zara.net/warm-b.jpg',
    'https://static.zara.net/warm-c.jpg',
  ]);

  // Enforce maxBytes eviction (tight byte cap fits only 1 image)
  const oneSize = WARM_PRODUCT_PHOTO_CACHE.get('https://static.zara.net/warm-c.jpg').bytes.byteLength;
  await resolveCloudVisualAsset({ id: 'b', imageUrl: 'https://static.zara.net/warm-b.jpg' }, {
    fetchImpl,
    warmCacheOptions: { now: t0, maxEntries: 10, maxBytes: oneSize + 64 },
  });
  assert.equal(WARM_PRODUCT_PHOTO_CACHE.size, 1);
  assert.ok(WARM_PRODUCT_PHOTO_CACHE.has('https://static.zara.net/warm-b.jpg'));
});

test('resolveCloudVisualAsset prefers licensed catalog_photo_cache_v1, retries transient 5xx once, and never retries 403', async (t) => {
  clearWarmProductPhotoCacheForTests();
  t.after(() => clearWarmProductPhotoCacheForTests());

  const validJpeg = await makeValidJpeg(160);
  const validSha = createHash('sha256').update(validJpeg).digest('hex');

  // 1) Transient 503 gets 1 bounded retry and succeeds into warm cache
  let attempts5xx = 0;
  const res5xx = await resolveCloudVisualAsset(
    { id: 'retry-sku', imageUrl: 'https://www.barbour.com/images/retry-503.jpg' },
    {
      fetchImpl: async () => {
        attempts5xx += 1;
        if (attempts5xx === 1) return new Response('unavailable', { status: 503 });
        return new Response(validJpeg, { status: 200, headers: { 'Content-Type': 'image/jpeg' } });
      },
    },
  );
  assert.equal(attempts5xx, 2);
  assert.ok(Buffer.isBuffer(res5xx.bytes));
  assert.ok(WARM_PRODUCT_PHOTO_CACHE.has('https://www.barbour.com/images/retry-503.jpg'));

  // 2) HTTP 403 is never retried and never cached
  let attempts403 = 0;
  await assert.rejects(
    () => resolveCloudVisualAsset(
      { id: 'deny-sku', imageUrl: 'https://www.barbour.com/images/deny-403.jpg' },
      {
        fetchImpl: async () => {
          attempts403 += 1;
          return new Response('forbidden', { status: 403 });
        },
      },
    ),
    (err) => err?.mediaFailure === 'http_403',
  );
  assert.equal(attempts403, 1);
  assert.ok(!WARM_PRODUCT_PHOTO_CACHE.has('https://www.barbour.com/images/deny-403.jpg'));

  // 3) Verified catalog_photo_cache_v1 record takes precedence over warm cache
  const licensedUrl = 'https://static.zara.net/assets/public/source/licensed-priority.jpg';
  const licensedRecord = {
    ...record,
    product_id: 'licensed-sku',
    source_image_url: licensedUrl,
    source_hash: productPhotoSourceHash('licensed-sku', licensedUrl),
    storage_path: 'licensed-stylist6/' + validSha.slice(0, 2) + '/' + validSha + '.jpg',
    image_sha256: validSha,
    rights_granted_at: new Date(Date.now() - 86400000).toISOString(),
    last_verified_at: new Date(Date.now() - 86400000).toISOString(),
  };
  let requestedHost = '';
  const licensedAsset = await resolveCloudVisualAsset(
    { id: 'licensed-sku', imageUrl: licensedUrl },
    {
      verifiedPhotoRows: new Map([['licensed-sku', licensedRecord]]),
      supabaseOrigin,
      fetchImpl: async (url) => {
        requestedHost = new URL(String(url)).hostname;
        return new Response(validJpeg, { status: 200, headers: { 'Content-Type': 'image/jpeg' } });
      },
    },
  );
  assert.equal(requestedHost, 'sxzdnsondpdofvupohhd.supabase.co');
  assert.ok(Buffer.isBuffer(licensedAsset.bytes));
});
