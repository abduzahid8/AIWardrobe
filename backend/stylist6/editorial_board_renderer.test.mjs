import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import sharp from 'sharp';
import {
  EDITORIAL_BOARD_RENDERER_VERSION,
  LOOK_BOARD_WIDTH,
  LOOK_BOARD_HEIGHT,
  PORTFOLIO_SHEET_WIDTH,
  PORTFOLIO_SHEET_HEIGHT,
  SHOWROOM_BOARD_WIDTH,
  SHOWROOM_BOARD_HEIGHT,
  SWAP_BOARD_WIDTH,
  SWAP_BOARD_HEIGHT,
  MAX_INPUT_IMAGE_BYTES,
  renderEditorialLookBoard,
  renderPortfolioComparisonSheet,
  renderVisualShowroomBoard,
  renderVisualSwapBoard,
  createPhotoByteCache,
  validateEditorialImageUrl,
  decodeNormalizedPhotoBytes,
  encodeBoundedJpeg,
} from './editorial_board_renderer.mjs';

async function syntheticPhoto(format, hexColor, w = 220, h = 300) {
  const base = sharp({ create: { width: w, height: h, channels: 3, background: hexColor } });
  if (format === 'png') return base.png().toBuffer();
  if (format === 'webp') return base.webp({ quality: 80 }).toBuffer();
  if (format === 'avif') return base.avif({ quality: 50 }).toBuffer();
  return base.jpeg({ quality: 80 }).toBuffer();
}

test('renderEditorialLookBoard renders a valid 1024x1024 studio JPEG decoding JPEG, PNG, WebP, and AVIF', async () => {
  assert.match(EDITORIAL_BOARD_RENDERER_VERSION, /editorial-board-renderer/);
  const [outerBytes, topBytes, bottomBytes, shoesBytes] = await Promise.all([
    syntheticPhoto('avif', '#8B6F4E', 240, 360),
    syntheticPhoto('webp', '#F2EDE4', 220, 260),
    syntheticPhoto('png', '#363C45', 220, 360),
    syntheticPhoto('jpeg', '#4E3426', 240, 180),
  ]);

  const items = [
    { id: 'sku-outer', slot: 'outerwear', brand: 'Loro Piana', price: 1250, currency: 'USD', bytes: outerBytes },
    { id: 'sku-top', slot: 'top', brand: 'COS', price: 95, currency: 'USD', bytes: topBytes },
    { id: 'sku-bottom', slot: 'bottom', brand: 'Massimo Dutti', price: 140, currency: 'USD', bytes: bottomBytes },
    { id: 'sku-shoes', slot: 'shoes', brand: 'Velasca', price: 320, currency: 'USD', bytes: shoesBytes },
  ];

  const board = await renderEditorialLookBoard(items, {
    title: 'Autumn Tailored Ease',
    subtitle: 'CLASSIC · WORK · 15°C',
  });

  assert.equal(board.ok, true);
  assert.equal(board.width, LOOK_BOARD_WIDTH);
  assert.equal(board.height, LOOK_BOARD_HEIGHT);
  assert.equal(board.mediaType, 'image/jpeg');
  assert.equal(board.allSlotsRendered, true);
  assert.ok(Buffer.isBuffer(board.jpegBuffer));
  assert.equal(board.sha256, createHash('sha256').update(board.jpegBuffer).digest('hex'));
  assert.equal(board.jpegBuffer[0], 0xff);
  assert.equal(board.jpegBuffer[1], 0xd8);
  assert.equal(board.jpegBuffer.readUInt16BE(board.jpegBuffer.length - 2), 0xffd9);

  // Verify decoded metadata and warm #F6F5F2 backdrop pixel via Sharp
  const meta = await sharp(board.jpegBuffer).metadata();
  assert.equal(meta.format, 'jpeg');
  assert.equal(meta.width, 1024);
  assert.equal(meta.height, 1024);

  const corner = await sharp(board.jpegBuffer)
    .extract({ left: 2, top: 2, width: 1, height: 1 })
    .raw()
    .toBuffer();
  // #F6F5F2 is (246, 245, 242); allow small JPEG quantization tolerance
  assert.ok(Math.abs(corner[0] - 246) <= 4 && Math.abs(corner[1] - 245) <= 4 && Math.abs(corner[2] - 242) <= 4);

  // Verify every input format was transparently decoded
  assert.equal(board.slotStatus.outerwear.status, 'rendered');
  assert.equal(board.slotStatus.outerwear.sourceFormat, 'avif');
  assert.equal(board.slotStatus.top.sourceFormat, 'webp');
  assert.equal(board.slotStatus.bottom.sourceFormat, 'png');
  assert.equal(board.slotStatus.shoes.sourceFormat, 'jpeg');
});

test('renderPortfolioComparisonSheet renders valid 1800x1000 high-res JPEGs for 3-look and 6-look portfolios', async () => {
  const palette = ['#2D384C', '#EFECE6', '#56595F', '#3F2A1E'];
  const bufs = await Promise.all(palette.map((c) => syntheticPhoto('jpeg', c, 180, 240)));
  const makeLook = (idx) => ({
    id: `look_${idx}`,
    title: `Direction ${idx + 1}`,
    editorialScore: 8.4 - idx * 0.2,
    items: ['outerwear', 'top', 'bottom', 'shoes'].map((slot, sIdx) => ({
      id: `item_${idx}_${sIdx}`,
      macroCategory: slot,
      bytes: bufs[(sIdx + idx) % bufs.length],
    })),
  });

  // 3-look flagship 3-column layout
  const threeSheet = await renderPortfolioComparisonSheet([makeLook(0), makeLook(1), makeLook(2)], {
    title: 'Classic Date Night Curation',
    subtitle: '3 DISTINCT DIRECTIONS',
  });
  assert.equal(threeSheet.ok, true);
  assert.equal(threeSheet.width, PORTFOLIO_SHEET_WIDTH);
  assert.equal(threeSheet.height, PORTFOLIO_SHEET_HEIGHT);
  assert.equal(threeSheet.mediaType, 'image/jpeg');
  assert.equal(threeSheet.allLooksRendered, true);
  assert.deepEqual(threeSheet.lookTokens, ['L00', 'L01', 'L02']);
  const meta3 = await sharp(threeSheet.jpegBuffer).metadata();
  assert.equal(meta3.format, 'jpeg');
  assert.equal(meta3.width, 1800);
  assert.equal(meta3.height, 1000);

  // 6-look 2x3 comparison layout
  const sixSheet = await renderPortfolioComparisonSheet(Array.from({ length: 6 }, (_, i) => makeLook(i)), {
    anonymizeLabels: true,
  });
  assert.equal(sixSheet.ok, true);
  assert.equal(sixSheet.width, 1800);
  assert.equal(sixSheet.height, 1000);
  assert.equal(sixSheet.lookTokens.length, 6);
  const meta6 = await sharp(sixSheet.jpegBuffer).metadata();
  assert.equal(meta6.width, 1800);
  assert.equal(meta6.height, 1000);
});

test('SSRF host validation blocks private IPs, HTTP, ports, credentials, and unallowlisted hosts with zero fetch', async () => {
  const blockedUrls = [
    'http://static.zara.net/photo.jpg',
    'https://127.0.0.1/secret.jpg',
    'https://169.254.169.254/latest/meta-data/',
    'https://localhost/admin.jpg',
    'https://10.0.0.1/internal.jpg',
    'https://192.168.1.5/nas.jpg',
    'https://static.zara.net:8443/photo.jpg',
    'https://user:pass@static.zara.net/photo.jpg',
    'https://evil.example.com/phish.jpg',
  ];
  for (const url of blockedUrls) {
    assert.equal(validateEditorialImageUrl(url).ok, false, `must block ${url}`);
  }
  assert.equal(validateEditorialImageUrl('https://static.zara.net/item/1.jpg').ok, true);

  let fetchCalls = 0;
  const board = await renderEditorialLookBoard(
    [
      { id: '1', slot: 'top', imageUrl: 'https://169.254.169.254/latest/meta-data/' },
      { id: '2', slot: 'bottom', imageUrl: 'https://evil.example.com/a.jpg' },
      { id: '3', slot: 'shoes', imageUrl: 'http://static.zara.net/c.jpg' },
    ],
    {
      requireAllPhotos: true,
      fetchImpl: async () => { fetchCalls++; throw new Error('must_never_fetch'); },
    },
  );
  assert.equal(fetchCalls, 0);
  assert.equal(board.ok, false);
  assert.equal(board.jpegBuffer, null);
  assert.equal(board.slotStatus.top.status, 'ssrf_blocked');
  assert.equal(board.slotStatus.bottom.status, 'host_not_allowlisted');
  assert.equal(board.slotStatus.shoes.status, 'unsafe_url');
});

test('bounded LRU photo byte cache serves 3 locked items with 0ms extra CDN fetch on surgical swap', async () => {
  const jpg = await syntheticPhoto('jpeg', '#607080', 180, 220);
  const swapJpg = await syntheticPhoto('jpeg', '#4A3728', 180, 220);
  const cache = createPhotoByteCache({ maxEntries: 16, maxBytes: 2 * 1024 * 1024 });

  const fetches = [];
  const fetchImpl = async (url) => {
    fetches.push(url);
    return new Response(url.includes('swap') ? swapJpg : jpg, { status: 200 });
  };

  const baseItems = [
    { id: 'o1', slot: 'outerwear', imageUrl: 'https://static.zara.net/o1.jpg' },
    { id: 't1', slot: 'top', imageUrl: 'https://static.zara.net/t1.jpg' },
    { id: 'b1', slot: 'bottom', imageUrl: 'https://static.zara.net/b1.jpg' },
    { id: 's1', slot: 'shoes', imageUrl: 'https://static.zara.net/s1.jpg' },
  ];

  const round1 = await renderEditorialLookBoard(baseItems, { photoCache: cache, fetchImpl, requireAllPhotos: true });
  assert.equal(round1.ok, true);
  assert.equal(fetches.length, 4);
  assert.equal(round1.cacheHits, 0);
  assert.equal(round1.cacheMisses, 4);

  // Surgical swap: lock outerwear/top/bottom, swap ONLY shoes
  const swappedItems = [
    ...baseItems.slice(0, 3),
    { id: 's2', slot: 'shoes', imageUrl: 'https://static.zara.net/s2-swap.jpg' },
  ];
  const round2 = await renderEditorialLookBoard(swappedItems, { photoCache: cache, fetchImpl, requireAllPhotos: true });
  assert.equal(round2.ok, true);
  assert.equal(fetches.length, 5, 'only the 1 newly swapped shoe should fetch from CDN');
  assert.equal(round2.cacheHits, 3, '3 locked items served straight from photo cache');
  assert.equal(round2.cacheMisses, 1);
  assert.notEqual(round2.sha256, round1.sha256);

  // Verify LRU eviction under tight byte cap
  const tinyCache = createPhotoByteCache({ maxEntries: 10, maxBytes: 100 * 1024 });
  const bigBuf = Buffer.alloc(60 * 1024, 1);
  assert.equal(tinyCache.set('k1', bigBuf), true);
  assert.equal(tinyCache.set('k2', bigBuf), true);
  assert.equal(tinyCache.has('k1'), false, 'oldest evicted when byte cap exceeded');
  assert.equal(tinyCache.has('k2'), true);
  assert.equal(tinyCache.stats().evictions, 1);
});

test('enforces byte cap and safely escapes XML/SVG injection in brand/title labels', async () => {
  await assert.rejects(
    () => decodeNormalizedPhotoBytes(Buffer.alloc(MAX_INPUT_IMAGE_BYTES + 1)),
    (err) => err.code === 'oversize',
  );

  const jpg = await syntheticPhoto('jpeg', '#998877', 120, 150);
  const board = await renderEditorialLookBoard(
    [
      { id: '1', slot: 'top', brand: '<script>alert(1)</script> & Co', price: 89, currency: 'USD', bytes: jpg },
      { id: '2', slot: 'bottom', brand: 'https://evil.example/x "Brand"', price: 120, currency: 'EUR', bytes: jpg },
      { id: '3', slot: 'shoes', brand: 'Atelier & Sons', price: 240, currency: 'USD', bytes: jpg },
    ],
    { title: 'Look <1> & "Date" https://secret.example/token' },
  );
  assert.equal(board.ok, true);
  assert.equal(board.slotStatus.outerwear.status, 'absent');
  const meta = await sharp(board.jpegBuffer).metadata();
  assert.equal(meta.width, 1024);
  assert.equal(meta.height, 1024);
});

test('stacks long title and subtitle vertically on 1024x1024 look boards with zero horizontal collision', async () => {
  const jpg = await syntheticPhoto('jpeg', '#887766', 120, 150);
  let capturedBaseSvg = '';
  const inspectingSharp = (input, opts) => {
    if (Buffer.isBuffer(input) && input.toString('utf8', 0, 40).includes('<svg')) {
      const text = input.toString('utf8');
      if (text.includes('S6-LIVE-06 AFTER')) capturedBaseSvg = text;
    }
    return sharp(input, opts);
  };
  const board = await renderEditorialLookBoard(
    [
      { id: 'o1', slot: 'outerwear', brand: 'Canali', price: 650, currency: 'USD', bytes: jpg },
      { id: 't1', slot: 'top', brand: 'Eton', price: 180, currency: 'USD', bytes: jpg },
      { id: 'b1', slot: 'bottom', brand: 'Incotex', price: 240, currency: 'USD', bytes: jpg },
      { id: 's1', slot: 'shoes', brand: 'Beckett Simonon', price: 229, currency: 'USD', bytes: jpg },
    ],
    {
      title: 'S6-LIVE-06 AFTER 1-TAP SHOE SWAP · Look 1 (Refined Evening Tailoring)',
      subtitle: 'Swapped Shoe: Beckett Simonon Dunham Brown Suede Derby ($229) · 13ms surgical swap',
      sharpImpl: inspectingSharp,
    },
  );
  assert.equal(board.ok, true);
  assert.ok(capturedBaseSvg.includes('y="42"'), 'title sits on top header baseline y=42');
  assert.ok(capturedBaseSvg.includes('x="36" y="66"'), 'subtitle stacks cleanly below title at y=66');
  assert.ok(!capturedBaseSvg.includes('x="988" y="54"'), 'legacy colliding same-baseline subtitle removed');
  const meta = await sharp(board.jpegBuffer).metadata();
  assert.equal(meta.width, 1024);
  assert.equal(meta.height, 1024);
});

test('renderVisualShowroomBoard renders a crisp 1600x1600 4-rack 32-SKU studio JPEG with bold T/L/B/S token overlays and AVIF/WebP/PNG/JPEG decoding', async () => {
  const [avifBuf, webpBuf, pngBuf, jpegBuf] = await Promise.all([
    syntheticPhoto('avif', '#EFECE6', 180, 240),
    syntheticPhoto('webp', '#263448', 180, 240),
    syntheticPhoto('png', '#4F5258', 180, 240),
    syntheticPhoto('jpeg', '#5B3D2E', 180, 140),
  ]);
  const makeSlotItems = (slot, buf, prefix) => Array.from({ length: 8 }, (_, idx) => ({
    id: `sku-${slot}-${idx + 1}`,
    macroCategory: slot,
    subtype: slot === 'top' ? 'dress-shirt' : slot === 'outerwear' ? 'blazer' : slot === 'bottom' ? 'tailored-trouser' : 'loafer',
    brand: `${prefix}House ${idx + 1}`,
    price: 90 + idx * 35,
    currency: 'USD',
    bytes: buf,
  }));

  const slotPools = {
    top: makeSlotItems('top', avifBuf, 'Top'),
    outerwear: makeSlotItems('outerwear', webpBuf, 'Coat'),
    bottom: makeSlotItems('bottom', pngBuf, 'Pant'),
    shoes: makeSlotItems('shoes', jpegBuf, 'Shoe'),
  };

  let capturedOverlaySvg = '';
  const inspectingSharp = (input, opts) => {
    const inst = sharp(input, opts);
    const origComposite = inst.composite.bind(inst);
    inst.composite = (layers) => {
      for (const layer of layers) {
        if (Buffer.isBuffer(layer?.input) && layer.input.toString('utf8', 0, 40).includes('<svg')) {
          capturedOverlaySvg = layer.input.toString('utf8');
        }
      }
      return origComposite(layers);
    };
    return inst;
  };

  const board = await renderVisualShowroomBoard(slotPools, {
    title: 'Milan Private Showroom',
    sharpImpl: inspectingSharp,
  });

  assert.equal(board.ok, true);
  assert.equal(board.width, SHOWROOM_BOARD_WIDTH);
  assert.equal(board.height, SHOWROOM_BOARD_HEIGHT);
  assert.equal(board.width, 1600);
  assert.equal(board.height, 1600);
  assert.equal(board.renderedCount, 32);
  assert.equal(board.totalRequested, 32);
  assert.ok(Buffer.isBuffer(board.jpegBuffer));
  assert.equal(board.sha256, createHash('sha256').update(board.jpegBuffer).digest('hex'));
  assert.equal(board.jpegBuffer[0], 0xff);
  assert.equal(board.jpegBuffer[1], 0xd8);
  assert.equal(board.jpegBuffer.readUInt16BE(board.jpegBuffer.length - 2), 0xffd9);

  // Verify Sharp metadata & warm #F6F5F2 canvas backdrop
  const meta = await sharp(board.jpegBuffer).metadata();
  assert.equal(meta.format, 'jpeg');
  assert.equal(meta.width, 1600);
  assert.equal(meta.height, 1600);
  const corner = await sharp(board.jpegBuffer).extract({ left: 2, top: 2, width: 1, height: 1 }).raw().toBuffer();
  assert.ok(Math.abs(corner[0] - 246) <= 4 && Math.abs(corner[1] - 245) <= 4 && Math.abs(corner[2] - 242) <= 4);

  // Verify exact token mapping & bold SVG overlays
  assert.equal(Object.keys(board.tokens).length, 32);
  assert.equal(board.tokens.T1.id, 'sku-top-1');
  assert.equal(board.tokens.T8.id, 'sku-top-8');
  assert.equal(board.tokens.L3.id, 'sku-outerwear-3');
  assert.equal(board.tokens.B5.id, 'sku-bottom-5');
  assert.equal(board.tokens.S2.id, 'sku-shoes-2');
  assert.equal(board.tokenMap.get('S8').id, 'sku-shoes-8');
  for (const tok of ['T1', 'T8', 'L3', 'B5', 'S2', 'S8']) {
    assert.ok(capturedOverlaySvg.includes(`>${tok}</text>`), `SVG must include crisp badge overlay for ${tok}`);
  }
});

test('renderVisualShowroomBoard honestly skips SSRF-blocked, HTTP-failed, and corrupted photos without emitting invalid tokens', async () => {
  const validJpg = await syntheticPhoto('jpeg', '#3A4B5C', 160, 220);
  const cache = createPhotoByteCache({ maxEntries: 32 });
  const fetchedUrls = [];
  const fetchImpl = async (url) => {
    fetchedUrls.push(url);
    if (url.includes('missing')) return new Response('not found', { status: 404 });
    if (url.includes('corrupt')) return new Response(Buffer.from('not-a-real-image-at-all-0123456789abcdef'), { status: 200 });
    return new Response(validJpg, { status: 200 });
  };

  const slotPools = {
    top: [
      { id: 't-ok-1', slot: 'top', brand: 'Eton', price: 180, currency: 'USD', imageUrl: 'https://static.zara.net/t1.jpg' },
      { id: 't-ssrf', slot: 'top', brand: 'Evil', price: 90, currency: 'USD', imageUrl: 'https://169.254.169.254/latest/meta-data/' },
      { id: 't-404', slot: 'top', brand: 'Gone', price: 90, currency: 'USD', imageUrl: 'https://static.zara.net/missing.jpg' },
      { id: 't-ok-2', slot: 'top', brand: 'COS', price: 95, currency: 'USD', imageUrl: 'https://static.zara.net/t2.jpg' },
    ],
    outerwear: [
      { id: 'l-corrupt', slot: 'outerwear', brand: 'BadImg', price: 320, currency: 'USD', imageUrl: 'https://static.zara.net/corrupt.jpg' },
      { id: 'l-ok-1', slot: 'outerwear', brand: 'Canali', price: 650, currency: 'USD', imageUrl: 'https://static.zara.net/l1.jpg' },
    ],
    bottom: [
      { id: 'b-ok-1', slot: 'bottom', brand: 'Incotex', price: 240, currency: 'USD', imageUrl: 'https://static.zara.net/b1.jpg' },
    ],
    shoes: [
      { id: 's-ok-1', slot: 'shoes', brand: 'Velasca', price: 290, currency: 'USD', imageUrl: 'https://static.zara.net/s1.jpg' },
    ],
  };

  const first = await renderVisualShowroomBoard(slotPools, { photoCache: cache, fetchImpl });
  assert.equal(first.ok, true);
  assert.equal(first.totalRequested, 8);
  assert.equal(first.renderedCount, 5, 'only 5 genuinely valid photos should render');
  assert.deepEqual(Object.keys(first.tokens).sort(), ['B1', 'L1', 'S1', 'T1', 'T2']);
  assert.equal(first.tokens.T1.id, 't-ok-1');
  assert.equal(first.tokens.T2.id, 't-ok-2');
  assert.equal(first.tokens.L1.id, 'l-ok-1');
  assert.ok(!fetchedUrls.some((u) => u.includes('169.254.169.254')), 'SSRF URL must never be fetched');
  assert.equal(first.skipped.length, 3);

  // Second render hits photoByteCache for all 5 valid URLs!
  const beforeFetches = fetchedUrls.length;
  const second = await renderVisualShowroomBoard(
    {
      top: [slotPools.top[0], slotPools.top[3]],
      outerwear: [slotPools.outerwear[1]],
      bottom: slotPools.bottom,
      shoes: slotPools.shoes,
    },
    { photoCache: cache, fetchImpl },
  );
  assert.equal(second.ok, true);
  assert.equal(second.cacheHits, 5);
  assert.equal(second.cacheMisses, 0);
  assert.equal(fetchedUrls.length, beforeFetches, 'cached showroom photos require 0 extra CDN fetches');
});

test('renderVisualSwapBoard renders a 1400x900 board with 3 locked garments on left (using photoCache) and R1..R6 candidates on right', async () => {
  const lockedJpg = await syntheticPhoto('jpeg', '#2B3A4D', 180, 260);
  const candJpg = await syntheticPhoto('webp', '#5D3D2A', 200, 160);
  const cache = createPhotoByteCache({ maxEntries: 32 });
  const fetches = [];
  const fetchImpl = async (url) => {
    fetches.push(url);
    if (url.includes('broken')) return new Response('gone', { status: 404 });
    return new Response(url.includes('cand') ? candJpg : lockedJpg, { status: 200 });
  };

  const lockedItems = [
    { id: 'lock-outer', macroCategory: 'outerwear', subtype: 'blazer', brand: 'Canali', price: 620, currency: 'USD', imageUrl: 'https://static.zara.net/lock-outer.jpg' },
    { id: 'lock-top', macroCategory: 'top', subtype: 'dress-shirt', brand: 'Eton', price: 185, currency: 'USD', imageUrl: 'https://static.zara.net/lock-top.jpg' },
    { id: 'lock-bottom', macroCategory: 'bottom', subtype: 'tailored-trouser', brand: 'Incotex', price: 245, currency: 'USD', imageUrl: 'https://static.zara.net/lock-bottom.jpg' },
  ];

  // Warm cache for the 3 locked items first (simulating post-look-board surgical swap!)
  await renderEditorialLookBoard(lockedItems, { photoCache: cache, fetchImpl });
  assert.equal(fetches.length, 3);

  const candidates = [
    { id: 'cand-1', macroCategory: 'shoes', subtype: 'loafer', brand: 'Velasca', price: 280, currency: 'USD', imageUrl: 'https://static.zara.net/cand-1.jpg' },
    { id: 'cand-broken', macroCategory: 'shoes', subtype: 'loafer', brand: 'Broken', price: 210, currency: 'USD', imageUrl: 'https://static.zara.net/cand-broken.jpg' },
    { id: 'cand-2', macroCategory: 'shoes', subtype: 'derby', brand: 'Carmina', price: 390, currency: 'USD', imageUrl: 'https://static.zara.net/cand-2.jpg' },
    { id: 'cand-3', macroCategory: 'shoes', subtype: 'oxford', brand: 'TLB Mallorca', price: 340, currency: 'USD', imageUrl: 'https://static.zara.net/cand-3.jpg' },
    { id: 'cand-4', macroCategory: 'shoes', subtype: 'chelsea', brand: 'Meermin', price: 260, currency: 'USD', imageUrl: 'https://static.zara.net/cand-4.jpg' },
    { id: 'cand-5', macroCategory: 'shoes', subtype: 'monk', brand: 'Berwick', price: 240, currency: 'USD', imageUrl: 'https://static.zara.net/cand-5.jpg' },
  ];

  let capturedOverlaySvg = '';
  const inspectingSharp = (input, opts) => {
    const inst = sharp(input, opts);
    const origComposite = inst.composite.bind(inst);
    inst.composite = (layers) => {
      for (const layer of layers) {
        if (Buffer.isBuffer(layer?.input) && layer.input.toString('utf8', 0, 40).includes('<svg')) {
          capturedOverlaySvg = layer.input.toString('utf8');
        }
      }
      return origComposite(layers);
    };
    return inst;
  };

  const swapBoard = await renderVisualSwapBoard(lockedItems, 'shoes', candidates, {
    photoCache: cache,
    fetchImpl,
    sharpImpl: inspectingSharp,
  });

  assert.equal(swapBoard.ok, true);
  assert.equal(swapBoard.width, SWAP_BOARD_WIDTH);
  assert.equal(swapBoard.height, SWAP_BOARD_HEIGHT);
  assert.equal(swapBoard.width, 1400);
  assert.equal(swapBoard.height, 900);
  assert.equal(swapBoard.renderedCount, 5, 'broken candidate skipped honestly; 5 rendered');
  assert.equal(swapBoard.cacheHits, 3, 'all 3 locked items hit photoCache at 0ms CDN overhead');
  assert.deepEqual(Object.keys(swapBoard.candidateTokens), ['R1', 'R2', 'R3', 'R4', 'R5']);
  assert.equal(swapBoard.candidateTokens.R1.id, 'cand-1');
  assert.equal(swapBoard.candidateTokens.R2.id, 'cand-2');
  assert.equal(swapBoard.candidateTokens.R5.id, 'cand-5');
  assert.equal(swapBoard.lockedSlotStatus.shoes.status, 'target_slot');
  assert.equal(swapBoard.lockedSlotStatus.outerwear.status, 'rendered');
  assert.ok(capturedOverlaySvg.includes('SWAP TARGET'));
  for (const tok of ['R1', 'R2', 'R3', 'R4', 'R5']) {
    assert.ok(capturedOverlaySvg.includes(`>${tok}</text>`), `Swap board SVG must include bold badge ${tok}`);
  }
  const meta = await sharp(swapBoard.jpegBuffer).metadata();
  assert.equal(meta.format, 'jpeg');
  assert.equal(meta.width, 1400);
  assert.equal(meta.height, 900);
});

test('Phase 10 Defect B: renderVisualShowroomBoard Wave-2 backfills failed downloads from deeper queue to reach 32/32 rendered photos', async () => {
  const validJpg = await syntheticPhoto('jpeg', '#2B3A4E', 180, 240);
  const fetchImpl = async (url) => {
    if (url.includes('/fail-')) return new Response('not found', { status: 404 });
    return new Response(validJpg, { status: 200 });
  };

  const makeQueuedRack = (slot) => Array.from({ length: 14 }, (_, idx) => ({
    id: `${slot}-${idx + 1}`,
    macroCategory: slot,
    brand: 'Atelier',
    price: 200,
    currency: 'USD',
    // Simulate 3 failed fetches inside the first 8 items of every rack!
    imageUrl: idx < 3
      ? `https://static.zara.net/fail-${slot}-${idx + 1}.jpg`
      : `https://static.zara.net/ok-${slot}-${idx + 1}.jpg`,
  }));

  const board = await renderVisualShowroomBoard(
    {
      top: makeQueuedRack('top'),
      outerwear: makeQueuedRack('outerwear'),
      bottom: makeQueuedRack('bottom'),
      shoes: makeQueuedRack('shoes'),
    },
    { maxPerSlot: 8, maxQueuePerSlot: 16, fetchImpl },
  );

  assert.equal(board.ok, true);
  assert.equal(board.renderedCount, 32, 'Wave-2 backfill must populate all 32/32 showroom tiles');
  assert.deepEqual(board.slotCounts, { top: 8, outerwear: 8, bottom: 8, shoes: 8 });
  assert.equal(board.tokensBySlot.top.length, 8);
  assert.equal(board.tokensBySlot.shoes.length, 8);
  assert.equal(board.skipped.length, 12, '12 failed primary URLs recorded honestly in skipped');
});

test('renderVisualShowroomBoard hedges stalled hung CDN at ~850ms, streams immediate 404 backfill, and preserves primary rank order', async () => {
  const validJpg = await syntheticPhoto('jpeg', '#32485C', 160, 220);
  const events = [];
  const startTime = performance.now();

  const fetchImpl = async (url, opts) => {
    events.push({ url, at: performance.now() - startTime });
    if (url.includes('/hung-top-1.jpg')) {
      return new Promise((_, reject) => {
        opts?.signal?.addEventListener('abort', () => {
          const err = new Error('Aborted');
          err.name = 'AbortError';
          reject(err);
        }, { once: true });
      });
    }
    if (url.includes('/fail-outerwear-2.jpg')) {
      return new Response('missing', { status: 404 });
    }
    if (url.includes('/slow-outerwear-1.jpg')) {
      await new Promise((r) => setTimeout(r, 120));
      return new Response(validJpg, { status: 200 });
    }
    return new Response(validJpg, { status: 200 });
  };

  const makeRack = (slot) => Array.from({ length: 12 }, (_, idx) => {
    let suffix = `ok-${slot}-${idx + 1}.jpg`;
    if (slot === 'top' && idx === 0) suffix = 'hung-top-1.jpg';
    if (slot === 'outerwear' && idx === 0) suffix = 'slow-outerwear-1.jpg';
    if (slot === 'outerwear' && idx === 1) suffix = 'fail-outerwear-2.jpg';
    return {
      id: `${slot}-${idx + 1}`,
      macroCategory: slot,
      brand: 'Atelier',
      price: 150 + idx * 10,
      currency: 'USD',
      imageUrl: `https://static.zara.net/${suffix}`,
    };
  });

  const board = await renderVisualShowroomBoard(
    {
      top: makeRack('top'),
      outerwear: makeRack('outerwear'),
      bottom: makeRack('bottom'),
      shoes: makeRack('shoes'),
    },
    { maxPerSlot: 8, maxQueuePerSlot: 12, deadlineMs: 6500, fetchImpl },
  );
  const elapsedMs = performance.now() - startTime;

  assert.equal(board.ok, true);
  assert.equal(board.renderedCount, 32, 'must reach full 32/32 even with hung CDN + 404');
  assert.deepEqual(board.slotCounts, { top: 8, outerwear: 8, bottom: 8, shoes: 8 });
  assert.ok(elapsedMs < 2000, `Wave-1 hung CDN must be hedged at ~850ms instead of 2400ms+ (got ${Math.round(elapsedMs)}ms)`);

  // Primary rank order preserved: slow outerwear-1 remains L1 ahead of outerwear-3..outerwear-8 and backfill outerwear-9
  assert.equal(board.tokens.L1.id, 'outerwear-1');
  assert.equal(board.tokens.L2.id, 'outerwear-3');
  assert.equal(board.tokens.L8.id, 'outerwear-9');
  assert.equal(board.tokens.T1.id, 'top-2');
  assert.equal(board.tokens.T8.id, 'top-9');

  // Outerwear backfill (#9) started immediately when outerwear-2 failed; top backfill (#9) waits for 850ms hedge
  const outerwearBackfillEvent = events.find((e) => e.url.includes('/ok-outerwear-9.jpg'));
  const topBackfillEvent = events.find((e) => e.url.includes('/ok-top-9.jpg'));
  assert.ok(outerwearBackfillEvent, 'outerwear backfill must run');
  assert.ok(topBackfillEvent, 'top backfill must run');
  assert.ok(outerwearBackfillEvent.at < 500, `outerwear backfill must stream immediately (got ${Math.round(outerwearBackfillEvent.at)}ms)`);
  assert.ok(topBackfillEvent.at >= 750 && topBackfillEvent.at < 1500, `top backfill waits for ~850ms hedge window (got ${Math.round(topBackfillEvent.at)}ms)`);
});

test('resolveItemRawBytes coalesces concurrent in-flight URL fetches per photoCache and passes rawBytesOnly: true to resolvePhoto', async () => {
  const jpg = await syntheticPhoto('jpeg', '#4B5D6B', 160, 200);
  const cache = createPhotoByteCache({ maxEntries: 32 });
  const fetchCounts = new Map();

  const fetchImpl = async (url) => {
    fetchCounts.set(url, (fetchCounts.get(url) || 0) + 1);
    await new Promise((r) => setTimeout(r, 40));
    return new Response(jpg, { status: 200 });
  };

  const sharedItems = [
    { id: 'o1', slot: 'outerwear', imageUrl: 'https://static.zara.net/shared-outer.jpg' },
    { id: 't1', slot: 'top', imageUrl: 'https://static.zara.net/shared-top.jpg' },
    { id: 'b1', slot: 'bottom', imageUrl: 'https://static.zara.net/shared-bottom.jpg' },
    { id: 's1', slot: 'shoes', imageUrl: 'https://static.zara.net/shared-shoes.jpg' },
  ];

  const [boardA, boardB] = await Promise.all([
    renderEditorialLookBoard(sharedItems, { photoCache: cache, fetchImpl, requireAllPhotos: true }),
    renderEditorialLookBoard(sharedItems, { photoCache: cache, fetchImpl, requireAllPhotos: true }),
  ]);

  assert.equal(boardA.ok, true);
  assert.equal(boardB.ok, true);
  for (const item of sharedItems) {
    assert.equal(fetchCounts.get(item.imageUrl), 1, `concurrent renders must coalesce ${item.imageUrl} to 1 fetch`);
  }

  // Also verify resolvePhoto receives { rawBytesOnly: true } and coalesces across concurrent calls
  const resolveCounts = new Map();
  let seenRawBytesOnly = false;
  const cache2 = createPhotoByteCache({ maxEntries: 32 });
  const resolvePhoto = async (item, _signal, opts) => {
    if (opts?.rawBytesOnly === true) seenRawBytesOnly = true;
    resolveCounts.set(item.imageUrl, (resolveCounts.get(item.imageUrl) || 0) + 1);
    await new Promise((r) => setTimeout(r, 30));
    return { bytes: jpg };
  };

  const [boardC, boardD] = await Promise.all([
    renderEditorialLookBoard(sharedItems, { photoCache: cache2, resolvePhoto, requireAllPhotos: true }),
    renderEditorialLookBoard(sharedItems, { photoCache: cache2, resolvePhoto, requireAllPhotos: true }),
  ]);
  assert.equal(boardC.ok, true);
  assert.equal(boardD.ok, true);
  assert.equal(seenRawBytesOnly, true);
  for (const item of sharedItems) {
    assert.equal(resolveCounts.get(item.imageUrl), 1, `concurrent resolvePhoto calls must coalesce ${item.imageUrl}`);
  }
});

test('renderVisualSwapBoard backfills up to 12 candidates under failed and hung CDNs to render full R1..R6', async () => {
  const lockedJpg = await syntheticPhoto('jpeg', '#2B3A4D', 180, 260);
  const candJpg = await syntheticPhoto('jpeg', '#6A4E3B', 200, 160);
  const cache = createPhotoByteCache({ maxEntries: 32 });
  const startedAt = performance.now();

  const fetchImpl = async (url, opts) => {
    if (url.includes('cand-fail')) return new Response('gone', { status: 404 });
    if (url.includes('cand-hung')) {
      return new Promise((_, reject) => {
        opts?.signal?.addEventListener('abort', () => {
          const err = new Error('Aborted');
          err.name = 'AbortError';
          reject(err);
        }, { once: true });
      });
    }
    return new Response(url.includes('cand') ? candJpg : lockedJpg, { status: 200 });
  };

  const lockedItems = [
    { id: 'lock-outer', macroCategory: 'outerwear', brand: 'Canali', price: 620, currency: 'USD', imageUrl: 'https://static.zara.net/swap-lock-outer.jpg' },
    { id: 'lock-top', macroCategory: 'top', brand: 'Eton', price: 185, currency: 'USD', imageUrl: 'https://static.zara.net/swap-lock-top.jpg' },
    { id: 'lock-bottom', macroCategory: 'bottom', brand: 'Incotex', price: 245, currency: 'USD', imageUrl: 'https://static.zara.net/swap-lock-bottom.jpg' },
  ];

  const candidates = [
    { id: 'cand-1', macroCategory: 'shoes', brand: 'Velasca', price: 280, currency: 'USD', imageUrl: 'https://static.zara.net/cand-1.jpg' },
    { id: 'cand-2-fail', macroCategory: 'shoes', brand: 'Fail', price: 210, currency: 'USD', imageUrl: 'https://static.zara.net/cand-fail-2.jpg' },
    { id: 'cand-3', macroCategory: 'shoes', brand: 'Carmina', price: 390, currency: 'USD', imageUrl: 'https://static.zara.net/cand-3.jpg' },
    { id: 'cand-4-hung', macroCategory: 'shoes', brand: 'Hung', price: 340, currency: 'USD', imageUrl: 'https://static.zara.net/cand-hung-4.jpg' },
    { id: 'cand-5', macroCategory: 'shoes', brand: 'Meermin', price: 260, currency: 'USD', imageUrl: 'https://static.zara.net/cand-5.jpg' },
    { id: 'cand-6', macroCategory: 'shoes', brand: 'Berwick', price: 240, currency: 'USD', imageUrl: 'https://static.zara.net/cand-6.jpg' },
    { id: 'cand-7-bf', macroCategory: 'shoes', brand: 'Alden', price: 520, currency: 'USD', imageUrl: 'https://static.zara.net/cand-7.jpg' },
    { id: 'cand-8-bf', macroCategory: 'shoes', brand: 'Crockett', price: 560, currency: 'USD', imageUrl: 'https://static.zara.net/cand-8.jpg' },
    { id: 'cand-9-bf', macroCategory: 'shoes', brand: 'Loake', price: 310, currency: 'USD', imageUrl: 'https://static.zara.net/cand-9.jpg' },
  ];

  const swapBoard = await renderVisualSwapBoard(lockedItems, 'shoes', candidates, {
    maxCandidates: 6,
    deadlineMs: 6500,
    photoCache: cache,
    fetchImpl,
  });
  const elapsedMs = performance.now() - startedAt;

  assert.equal(swapBoard.ok, true);
  assert.equal(swapBoard.renderedCount, 6);
  assert.deepEqual(Object.keys(swapBoard.candidateTokens), ['R1', 'R2', 'R3', 'R4', 'R5', 'R6']);
  assert.equal(swapBoard.candidateTokens.R1.id, 'cand-1');
  assert.equal(swapBoard.candidateTokens.R2.id, 'cand-3');
  assert.equal(swapBoard.candidateTokens.R3.id, 'cand-5');
  assert.equal(swapBoard.candidateTokens.R4.id, 'cand-6');
  assert.equal(swapBoard.candidateTokens.R5.id, 'cand-7-bf');
  assert.equal(swapBoard.candidateTokens.R6.id, 'cand-8-bf');
  assert.equal(swapBoard.skippedCandidates.length, 2);
  assert.ok(elapsedMs < 2000, `Swap board hung candidate must be hedged cleanly at ~850ms (got ${Math.round(elapsedMs)}ms)`);
});

test('encodeBoundedJpeg avoids clone re-compositing via single raw rasterization and preserves mock pipeline compatibility; decodeNormalizedPhotoBytes decodes in one sharpImpl call', async () => {
  // 1. Verify decodeNormalizedPhotoBytes invokes sharpImpl only once when width & height are provided
  const jpg = await syntheticPhoto('jpeg', '#5A4A3A', 120, 160);
  let sharpCallsForDecode = 0;
  const countingDecodeSharp = (input, opts) => {
    sharpCallsForDecode++;
    return sharp(input, opts);
  };
  const decoded = await decodeNormalizedPhotoBytes(jpg, { width: 80, height: 100, sharpImpl: countingDecodeSharp });
  assert.equal(sharpCallsForDecode, 1, 'decodeNormalizedPhotoBytes must use single sharpImpl instance');
  assert.equal(decoded.info.width, 80);
  assert.equal(decoded.info.height, 100);

  // 2. Verify high-entropy Look Board stepping down through qualities never calls pipeline.clone() and composites only once
  const noisyRgb = Buffer.alloc(240 * 320 * 3);
  for (let i = 0; i < noisyRgb.length; i++) {
    noisyRgb[i] = (i * 73 + (i >> 3) * 41) & 0xff;
  }
  const noisyJpg = await sharp(noisyRgb, { raw: { width: 240, height: 320, channels: 3 } }).jpeg({ quality: 95 }).toBuffer();

  let compositeCalls = 0;
  let cloneCalls = 0;
  let rawRasterCalls = 0;
  const spySharp = (input, opts) => {
    const inst = sharp(input, opts);
    const origComposite = inst.composite.bind(inst);
    const origClone = inst.clone.bind(inst);
    const origRaw = inst.raw.bind(inst);
    inst.composite = (layers) => {
      compositeCalls++;
      return origComposite(layers);
    };
    inst.clone = () => {
      cloneCalls++;
      return origClone();
    };
    inst.raw = () => {
      rawRasterCalls++;
      return origRaw();
    };
    return inst;
  };

  // Pick a tight maxOutputBytes so quality 78 exceeds it and forces raw rasterization + lower quality encode
  const firstPassBoard = await renderEditorialLookBoard(
    [
      { id: 'n1', slot: 'outerwear', brand: 'Test', bytes: noisyJpg },
      { id: 'n2', slot: 'top', brand: 'Test', bytes: noisyJpg },
      { id: 'n3', slot: 'bottom', brand: 'Test', bytes: noisyJpg },
      { id: 'n4', slot: 'shoes', brand: 'Test', bytes: noisyJpg },
    ],
    { sharpImpl: spySharp },
  );
  assert.equal(firstPassBoard.ok, true);
  const tightCap = Math.max(20 * 1024, firstPassBoard.jpegBuffer.length - 8 * 1024);

  compositeCalls = 0;
  cloneCalls = 0;
  rawRasterCalls = 0;
  const boundedBoard = await renderEditorialLookBoard(
    [
      { id: 'n1', slot: 'outerwear', brand: 'Test', bytes: noisyJpg },
      { id: 'n2', slot: 'top', brand: 'Test', bytes: noisyJpg },
      { id: 'n3', slot: 'bottom', brand: 'Test', bytes: noisyJpg },
      { id: 'n4', slot: 'shoes', brand: 'Test', bytes: noisyJpg },
    ],
    { sharpImpl: spySharp, maxOutputBytes: tightCap },
  );
  assert.equal(boundedBoard.ok, true);
  assert.ok(boundedBoard.jpegBuffer.length <= tightCap);
  assert.equal(compositeCalls, 1, 'composited pipeline constructed once');
  assert.equal(cloneCalls, 0, 'encodeBoundedJpeg must NOT call sharpPipeline.clone() when .raw() is available');
  // raw() is called 4 times by decodeNormalizedPhotoBytes (once per slot) + 1 time by encodeBoundedJpeg = 5
  assert.equal(rawRasterCalls, 5, 'encodeBoundedJpeg rasterizes composited canvas to raw buffer ONCE');

  // 3. Verify mock pipeline compatibility when .raw() / resolveWithObject isn't supported
  let mockCloneCalls = 0;
  const makeMockPipeline = () => {
    let q = 78;
    const pipe = {
      clone() {
        mockCloneCalls++;
        return makeMockPipeline();
      },
      jpeg(opts) {
        q = opts.quality;
        return pipe;
      },
      async toBuffer() {
        return q >= 75 ? Buffer.alloc(50_000, 1) : Buffer.alloc(10_000, 2);
      },
    };
    return pipe;
  };
  const mockEncoded = await encodeBoundedJpeg(makeMockPipeline(), 20_000, [78, 68]);
  assert.equal(mockEncoded.ok, true);
  assert.equal(mockEncoded.quality, 68);
  assert.equal(mockEncoded.buffer.length, 10_000);
  assert.equal(mockCloneCalls, 1);
});

test('renderVisualShowroomBoard launches all 32 primary rack items concurrently without starving shoes and exits cleanly on abort', async () => {
  const makeSlot = (slot) => Array.from({ length: 8 }, (_, i) => ({
    id: `${slot}-${i}`,
    imageUrl: `https://images.zara.net/${slot}-${i}.jpg`,
  }));
  const startedUrls = [];
  const startedAt = Date.now();
  const res = await renderVisualShowroomBoard(
    {
      top: makeSlot('top'),
      outerwear: makeSlot('outerwear'),
      bottom: makeSlot('bottom'),
      shoes: makeSlot('shoes'),
    },
    {
      authorizePhoto: () => true,
      deadlineMs: 500,
      fetchImpl: async (url, init) => {
        startedUrls.push(url.split('/').pop());
        return new Promise((_resolve, reject) => {
          init?.signal?.addEventListener('abort', () => reject(new Error('aborted')), { once: true });
        });
      },
    },
  );
  const elapsedMs = Date.now() - startedAt;
  assert.equal(res.ok, false);
  const first32 = startedUrls.slice(0, 32);
  assert.equal(first32.filter((u) => u.startsWith('top-')).length, 8);
  assert.equal(first32.filter((u) => u.startsWith('outerwear-')).length, 8);
  assert.equal(first32.filter((u) => u.startsWith('bottom-')).length, 8);
  assert.equal(first32.filter((u) => u.startsWith('shoes-')).length, 8, 'shoes rack must never be starved on initial 32-item wave');
  assert.ok(elapsedMs < 1_500, `aborted showroom fetch should settle promptly (took ${elapsedMs}ms)`);
});

test('renderVisualSwapBoard cuts off fetch phase before deadlineMs and composites decoded candidates when one candidate hangs', async () => {
  const fastJpg = await sharp({
    create: { width: 120, height: 150, channels: 3, background: { r: 70, g: 82, b: 96 } },
  }).jpeg({ quality: 82 }).toBuffer();

  const lockedItems = [
    { id: 'lk-top', slot: 'top', brand: 'Test', imageUrl: 'https://images.zara.net/lk-top.jpg' },
    { id: 'lk-out', slot: 'outerwear', brand: 'Test', imageUrl: 'https://images.zara.net/lk-out.jpg' },
    { id: 'lk-bot', slot: 'bottom', brand: 'Test', imageUrl: 'https://images.zara.net/lk-bot.jpg' },
  ];
  const candidates = [
    ...Array.from({ length: 5 }, (_, i) => ({
      id: `cand-fast-${i}`,
      slot: 'shoes',
      brand: 'FastBrand',
      imageUrl: `https://images.zara.net/cand-fast-${i}.jpg`,
    })),
    { id: 'cand-hung', slot: 'shoes', brand: 'HungBrand', imageUrl: 'https://images.zara.net/cand-hung.jpg' },
    { id: 'cand-hung-bf', slot: 'shoes', brand: 'HungBrand2', imageUrl: 'https://images.zara.net/cand-hung-bf.jpg' },
  ];

  const board = await renderVisualSwapBoard(lockedItems, 'shoes', candidates, {
    authorizePhoto: () => true,
    deadlineMs: 1_200,
    fetchImpl: async (url, init) => {
      if (String(url).includes('hung')) {
        return new Promise((_resolve, reject) => {
          init?.signal?.addEventListener('abort', () => reject(new Error('aborted')), { once: true });
        });
      }
      return new Response(fastJpg, { status: 200, headers: { 'Content-Type': 'image/jpeg' } });
    },
  });

  assert.equal(board.ok, true, `renderVisualSwapBoard must composite 5 decoded candidates instead of aborting on 1 hung candidate (error=${board.error})`);
  assert.equal(board.renderedCount, 5);
  assert.ok(Buffer.isBuffer(board.jpegBuffer) && board.jpegBuffer.length > 5_000);
});
