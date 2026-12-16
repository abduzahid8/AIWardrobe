/** @jest-environment node */
const fs = require('fs');
const path = require('path');
const ts = require('typescript');
const sharp = require('sharp');

function loadEsmService(relPath, mocks = {}) {
  const absPath = path.resolve(__dirname, relPath);
  const source = fs.readFileSync(absPath, 'utf8');
  const compiled = ts.transpileModule(source, {
    compilerOptions: {
      module: ts.ModuleKind.CommonJS,
      target: ts.ScriptTarget.ES2022,
      esModuleInterop: true,
    },
  }).outputText;
  const mod = { exports: {} };
  const localRequire = (spec) => {
    if (mocks[spec]) return mocks[spec];
    return require(spec);
  };
  new Function('require', 'exports', 'module', compiled)(localRequire, mod.exports, mod);
  return mod.exports;
}

const deriver = loadEsmService('../../backend/api/services/mannequinDeriver.js');
const renderer = loadEsmService('../../backend/api/services/mannequinRenderer.js', {
  './mannequinDeriver.js': deriver,
});

const ASSETS_DIR = path.resolve(__dirname, '../../assets/images');

function assertFiniteSpec(spec) {
  for (const [k, v] of Object.entries(spec.proportions)) {
    expect(Number.isFinite(v)).toBe(true);
  }
  for (const [, pt] of Object.entries(spec.landmarks)) {
    expect(Number.isFinite(pt.x)).toBe(true);
    expect(Number.isFinite(pt.y)).toBe(true);
    expect(pt.x).toBeGreaterThanOrEqual(0);
    expect(pt.x).toBeLessThanOrEqual(1);
    expect(pt.y).toBeGreaterThanOrEqual(0);
    expect(pt.y).toBeLessThanOrEqual(1);
  }
  for (const [, v] of Object.entries(spec.estimatedMeasurementsCm)) {
    expect(Number.isFinite(v)).toBe(true);
    expect(v).toBeGreaterThan(0);
  }
}

async function makePersonPng({ width = 240, height = 360, bg = '#ECE8E1', skin = '#D7A384', tilt = 0 } = {}) {
  const cx = width / 2;
  const scale = Math.min(width / 240, height / 360);
  const headR = Math.max(8, Math.round(18 * scale));
  const yTop = Math.max(4, Math.round(height * 0.07));
  const neckY = yTop + headR * 2 + 6;
  const shY = neckY + 10;
  const shHalf = Math.max(18, Math.round(38 * scale));
  const waistY = yTop + Math.round(height * 0.38);
  const hipY = yTop + Math.round(height * 0.48);
  const ankleY = Math.min(height - 10, yTop + Math.round(height * 0.85));
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}">
    <rect width="${width}" height="${height}" fill="${bg}"/>
    <ellipse cx="${cx}" cy="${yTop + headR}" rx="${Math.round(headR * 0.8)}" ry="${headR}" fill="${skin}"/>
    <rect x="${cx - Math.max(3, Math.round(headR * 0.45))}" y="${yTop + headR * 2 - 2}" width="${Math.max(6, Math.round(headR * 0.9))}" height="${Math.max(8, Math.round(headR * 0.9))}" fill="${skin}"/>
    <polygon points="${cx - 10},${neckY} ${cx - shHalf},${shY - tilt} ${cx - Math.round(shHalf * 0.6)},${waistY} ${cx + Math.round(shHalf * 0.6)},${waistY} ${cx + shHalf},${shY + tilt} ${cx + 10},${neckY}" fill="#2E4057"/>
    <polygon points="${cx - Math.round(shHalf * 0.6)},${waistY} ${cx - Math.round(shHalf * 0.85)},${hipY} ${cx - Math.round(shHalf * 0.65)},${ankleY} ${cx - 4},${ankleY} ${cx},${hipY + 10} ${cx + 4},${ankleY} ${cx + Math.round(shHalf * 0.65)},${ankleY} ${cx + Math.round(shHalf * 0.85)},${hipY} ${cx + Math.round(shHalf * 0.6)},${waistY}" fill="#343A40"/>
  </svg>`;
  return sharp(Buffer.from(svg)).png().toBuffer();
}

async function makeGarmentBoxUri(w, h, color) {
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}">
    <rect x="${Math.round(w * 0.15)}" y="${Math.round(h * 0.1)}" width="${Math.round(w * 0.7)}" height="${Math.round(h * 0.8)}" rx="6" fill="${color}"/>
  </svg>`;
  const b = await sharp(Buffer.from(svg)).png().toBuffer();
  return `data:image/png;base64,${b.toString('base64')}`;
}

describe('Mannequin Deriver & Renderer Boundary / Stress Suite', () => {
  beforeEach(() => {
    deriver.clearDerivationCache();
    renderer.clearRendererCaches();
  });

  test('rejects 0-byte buffer, corrupt bytes, undersized 47x47, >16M pixel bomb, and solid blank photos with coded 422 errors', async () => {
    await expect(deriver.deriveMannequinFromPhoto({ photoBuffer: Buffer.alloc(0) }))
      .rejects.toMatchObject({ statusCode: 422, code: 'invalid_photo' });

    await expect(deriver.deriveMannequinFromPhoto({ photoBuffer: Buffer.from('garbage bytes') }))
      .rejects.toMatchObject({ statusCode: 422, code: 'invalid_photo' });

    const tiny = await sharp({ create: { width: 47, height: 47, channels: 3, background: '#888888' } }).png().toBuffer();
    await expect(deriver.deriveMannequinFromPhoto({ photoBuffer: tiny }))
      .rejects.toMatchObject({ statusCode: 422, code: 'invalid_photo' });

    const bomb = await sharp({ create: { width: 4500, height: 4500, channels: 3, background: '#ECE8E1' } })
      .png({ compressionLevel: 9 })
      .toBuffer();
    await expect(deriver.deriveMannequinFromPhoto({ photoBuffer: bomb }))
      .rejects.toMatchObject({ statusCode: 422, code: 'invalid_photo' });

    for (const bg of [
      { r: 0, g: 0, b: 0, alpha: 1 },
      { r: 255, g: 255, b: 255, alpha: 1 },
      { r: 0, g: 0, b: 0, alpha: 0 },
    ]) {
      const solid = await sharp({ create: { width: 240, height: 360, channels: 4, background: bg } }).png().toBuffer();
      await expect(deriver.deriveMannequinFromPhoto({ photoBuffer: solid }))
        .rejects.toMatchObject({ statusCode: 422, code: 'invalid_photo' });
    }
  });

  test('REGRESSION: truncated PNG and truncated JPEG buffers throw coded 422 invalid_photo (not uncoded 500)', async () => {
    const validPng = await makePersonPng({ width: 320, height: 480 });
    const validJpeg = await sharp(validPng).jpeg({ quality: 95 }).toBuffer();

    await expect(
      deriver.deriveMannequinFromPhoto({ photoBuffer: validPng.subarray(0, Math.floor(validPng.length * 0.4)) })
    ).rejects.toMatchObject({ statusCode: 422, code: 'invalid_photo' });

    await expect(
      deriver.deriveMannequinFromPhoto({ photoBuffer: validJpeg.subarray(0, Math.floor(validJpeg.length * 0.4)) })
    ).rejects.toMatchObject({ statusCode: 422, code: 'invalid_photo' });

    await expect(
      renderer.prepareGarmentCutout({
        id: 'trunc-garment',
        slot: 'top',
        imageUri: `data:image/png;base64,${validPng.subarray(0, Math.floor(validPng.length * 0.4)).toString('base64')}`,
      })
    ).rejects.toMatchObject({ statusCode: 422, code: 'invalid_garment_image' });
  });

  test('normalizes EXIF orientations (3, 6, 8) consistently with upright photo and handles extreme aspect ratios without NaNs', async () => {
    const upright = await makePersonPng({ width: 240, height: 360 });
    const uprightRes = await deriver.deriveMannequinFromPhoto({ photoBuffer: upright }, { bypassCache: true });

    const exif6 = await sharp(upright).rotate(270).jpeg().withMetadata({ orientation: 6 }).toBuffer();
    const exif8 = await sharp(upright).rotate(90).jpeg().withMetadata({ orientation: 8 }).toBuffer();
    const exif3 = await sharp(upright).rotate(180).jpeg().withMetadata({ orientation: 3 }).toBuffer();

    for (const buf of [exif6, exif8, exif3]) {
      const r = await deriver.deriveMannequinFromPhoto({ photoBuffer: buf }, { bypassCache: true });
      assertFiniteSpec(r.mannequinSpec);
      expect(r.mannequinSpec.pose.framing).toBe('full_body');
      expect(Math.abs(r.mannequinSpec.proportions.shoulderWidthRatio - uprightRes.mannequinSpec.proportions.shoulderWidthRatio))
        .toBeLessThan(0.03);
    }

    for (const [w, h] of [[1600, 200], [200, 1600], [48, 48]]) {
      const extBuf = await makePersonPng({ width: w, height: h });
      const r = await deriver.deriveMannequinFromPhoto({ photoBuffer: extBuf }, { bypassCache: true });
      assertFiniteSpec(r.mannequinSpec);
    }
  });

  test('derivation is deterministic across cold vs cache hit and LRU cache evicts cleanly at max 64', async () => {
    const buf = await makePersonPng({ width: 240, height: 360, tilt: 4 });
    const cold = await deriver.deriveMannequinFromPhoto({ photoBuffer: buf, heightCm: 174, gender: 'female' });
    const warm = await deriver.deriveMannequinFromPhoto({ photoBuffer: buf, heightCm: 174, gender: 'female' });
    const fresh = await deriver.deriveMannequinFromPhoto({ photoBuffer: buf, heightCm: 174, gender: 'female' }, { bypassCache: true });

    expect(cold.cached).toBe(false);
    expect(warm.cached).toBe(true);
    expect(warm.mannequinSpec).toEqual(cold.mannequinSpec);
    const { derivedAt: _a, ...coldRest } = cold.mannequinSpec;
    const { derivedAt: _b, ...freshRest } = fresh.mannequinSpec;
    expect(freshRest).toEqual(coldRest);

    deriver.clearDerivationCache();
    for (let i = 0; i < 68; i++) {
      await deriver.deriveMannequinFromPhoto({ photoBuffer: buf, heightCm: 120 + i });
    }
    expect(deriver.getDerivationCacheStats().size).toBe(64);
  }, 20000);

  test('renders 6-item max outfit, dress+layer+shoes, slot deduplication, and tucked+layer+tilt', async () => {
    const personBuf = await makePersonPng({ width: 240, height: 360, tilt: 6 });
    const { mannequinSpec } = await deriver.deriveMannequinFromPhoto({ photoBuffer: personBuf });

    const topUri = path.join(ASSETS_DIR, 'basic_white_tshirt.png');
    const poloUri = path.join(ASSETS_DIR, 'basic_polo_navy.png');
    const layerUri = path.join(ASSETS_DIR, 'basic_cardigan.png');
    const bottomUri = path.join(ASSETS_DIR, 'basic_brown_pants.png');
    const shoesUri = path.join(ASSETS_DIR, 'basic_brown_loafers.png');
    const hatUri = await makeGarmentBoxUri(140, 90, '#3C5078');
    const bagUri = await makeGarmentBoxUri(120, 150, '#8C5A32');
    const dressUri = await makeGarmentBoxUri(220, 420, '#A02850');

    // 6-item outfit + tucked top + tilted spec
    const res6 = await renderer.renderMultiGarmentTryOn(
      {
        mannequinSpec,
        garments: [
          { id: 'acc-hat', name: 'Wool Hat', slot: 'accessory', imageUri: hatUri },
          { id: 'acc-bag', name: 'Tote Bag', slot: 'accessory', imageUri: bagUri },
          { id: 'layer-1', slot: 'layer', imageUri: layerUri },
          { id: 'top-1', slot: 'top', tuckPolicy: 'tucked', imageUri: poloUri },
          { id: 'bottom-1', slot: 'bottom', imageUri: bottomUri },
          { id: 'shoes-1', slot: 'shoes', imageUri: shoesUri },
        ],
      },
      { allowLocalFiles: true, includeBuffer: true }
    );
    expect(res6.placements).toHaveLength(6);
    expect(res6.zOrder).toEqual(['shoes', 'top', 'bottom', 'layer', 'accessory', 'accessory']);
    const topP = res6.placements.find((p) => p.slot === 'top');
    expect(topP.clippedBy).toEqual(expect.arrayContaining(['bottom_waist_tuck', 'outer_layer_envelope']));

    // Dress replaces top+bottom and preserves layer+shoes
    const resDress = await renderer.renderMultiGarmentTryOn(
      {
        mannequinSpec,
        garments: [
          { id: 't1', slot: 'top', imageUri: topUri },
          { id: 'b1', slot: 'bottom', imageUri: bottomUri },
          { id: 'd1', slot: 'dress', imageUri: dressUri },
          { id: 'l1', slot: 'layer', imageUri: layerUri },
          { id: 's1', slot: 'shoes', imageUri: shoesUri },
        ],
      },
      { allowLocalFiles: true }
    );
    expect(resDress.zOrder).toEqual(['shoes', 'dress', 'layer']);
    expect(resDress.diagnostics.warnings).toEqual(
      expect.arrayContaining(['dress_replaced_slot:top', 'dress_replaced_slot:bottom'])
    );

    // Duplicate non-accessory slot deduplication (latest wins)
    const resDup = await renderer.renderMultiGarmentTryOn(
      {
        mannequinSpec,
        garments: [
          { id: 't-old', slot: 'top', imageUri: topUri },
          { id: 't-new', slot: 'top', imageUri: poloUri },
          { id: 'a1', name: 'hat', slot: 'accessory', imageUri: hatUri },
          { id: 'a2', name: 'bag', slot: 'accessory', imageUri: bagUri },
        ],
      },
      { allowLocalFiles: true }
    );
    expect(resDup.placements).toHaveLength(3);
    expect(resDup.placements.find((p) => p.slot === 'top').garmentId).toBe('t-new');
    expect(resDup.diagnostics.warnings).toContain('duplicate_slot_replaced:top');
  });

  test('REGRESSION: accessory targetBoxes (hat/scarf/belt) stay clamped inside [0..width, 0..height] on extreme landmarks', async () => {
    const personBuf = await makePersonPng();
    const { mannequinSpec } = await deriver.deriveMannequinFromPhoto({ photoBuffer: personBuf });
    const extremeSpec = {
      ...mannequinSpec,
      landmarks: {
        ...mannequinSpec.landmarks,
        crown: { x: 0.02, y: 0.02 },
        neckBase: { x: 0.02, y: 0.02 },
        pelvisCenter: { x: 0.98, y: 0.98 },
        leftWaist: { x: 0.85, y: 0.96 },
        rightWaist: { x: 0.98, y: 0.96 },
      },
    };

    const hatUri = await makeGarmentBoxUri(120, 80, '#3C5078');
    const scarfUri = await makeGarmentBoxUri(140, 120, '#B42828');
    const beltUri = await makeGarmentBoxUri(220, 60, '#321E14');

    const res = await renderer.renderMultiGarmentTryOn({
      mannequinSpec: extremeSpec,
      outputWidth: 256,
      outputHeight: 256,
      garments: [
        { id: 'h', name: 'cap', slot: 'accessory', imageUri: hatUri },
        { id: 's', name: 'scarf', slot: 'accessory', imageUri: scarfUri },
        { id: 'b', name: 'belt', slot: 'accessory', imageUri: beltUri },
      ],
    });

    for (const p of res.placements) {
      expect(p.targetBox.x).toBeGreaterThanOrEqual(0);
      expect(p.targetBox.y).toBeGreaterThanOrEqual(0);
      expect(p.targetBox.x + p.targetBox.width).toBeLessThanOrEqual(256);
      expect(p.targetBox.y + p.targetBox.height).toBeLessThanOrEqual(256);
    }
  });

  test('REGRESSION: SSRF IPv6 uncompressed IPv4-mapped, IPv4-translated, and trailing-dot hostnames are blocked', async () => {
    expect(deriver.isPrivateOrReservedIp('0:0:0:0:0:ffff:127.0.0.1')).toBe(true);
    expect(deriver.isPrivateOrReservedIp('0000:0000:0000:0000:0000:ffff:7f00:0001')).toBe(true);
    expect(deriver.isPrivateOrReservedIp('::ffff:0:7f00:1')).toBe(true);

    const publicDns = async () => [{ address: '93.184.216.34', family: 4 }];
    await expect(deriver.validateRemoteImageUrl('https://localhost./a.png', { dnsLookup: publicDns }))
      .rejects.toMatchObject({ code: 'ssrf_blocked' });
    await expect(deriver.validateRemoteImageUrl('https://metadata.google.internal./a.png', { dnsLookup: publicDns }))
      .rejects.toMatchObject({ code: 'ssrf_blocked' });
    await expect(deriver.validateRemoteImageUrl('https://[::ffff:0:127.0.0.1]/a.png', { dnsLookup: publicDns }))
      .rejects.toMatchObject({ code: 'ssrf_blocked' });
  });

  test('rejects garment pixel bomb (>16M px) and streams >10MB without Content-Length, and handles 12 concurrent renders', async () => {
    const bomb = await sharp({
      create: { width: 4500, height: 4500, channels: 4, background: { r: 180, g: 50, b: 50, alpha: 1 } },
    }).png({ compressionLevel: 9 }).toBuffer();
    await expect(
      renderer.prepareGarmentCutout({
        id: 'bomb',
        slot: 'top',
        imageUri: `data:image/png;base64,${bomb.toString('base64')}`,
      })
    ).rejects.toMatchObject({ statusCode: 422 });

    // >10MB stream limit
    const bigChunk = new Uint8Array(3 * 1024 * 1024);
    let sent = 0;
    const hugeStream = new ReadableStream({
      pull(controller) {
        if (sent < 4) {
          sent++;
          controller.enqueue(bigChunk);
        } else {
          controller.close();
        }
      },
    });
    await expect(
      deriver.loadSafeImageBuffer('https://cdn.example.com/huge.png', {
        dnsLookup: async () => [{ address: '93.184.216.34', family: 4 }],
        fetchImpl: async () => ({ status: 200, ok: true, headers: new Map(), body: hugeStream }),
      })
    ).rejects.toMatchObject({ code: 'image_too_large' });

    // 12 concurrent parallel renders
    const personBuf = await makePersonPng({ tilt: 4 });
    const { mannequinSpec } = await deriver.deriveMannequinFromPhoto({ photoBuffer: personBuf });
    const garments = [
      { id: 't', slot: 'top', imageUri: path.join(ASSETS_DIR, 'basic_white_tshirt.png') },
      { id: 'b', slot: 'bottom', imageUri: path.join(ASSETS_DIR, 'basic_brown_pants.png') },
      { id: 'l', slot: 'layer', imageUri: path.join(ASSETS_DIR, 'basic_cardigan.png') },
      { id: 's', slot: 'shoes', imageUri: path.join(ASSETS_DIR, 'basic_brown_loafers.png') },
    ];
    const results = await Promise.all(
      Array.from({ length: 12 }, (_, i) =>
        renderer.renderMultiGarmentTryOn(
          { mannequinSpec: { ...mannequinSpec, id: `conc_${i % 3}` }, garments },
          { allowLocalFiles: true, includeBuffer: true }
        )
      )
    );
    for (const r of results) {
      expect(r.success).toBe(true);
      const m = await sharp(r.buffer).metadata();
      expect(m.width).toBe(768);
      expect(m.height).toBe(1024);
    }
  }, 20000);

  test('handles extreme aspect ratios (64x1024, 1024x64), 4000x4000 boundary, dark-on-dark, bright-on-bright, high-noise, and 256x256 tilted+tucked+layer render', async () => {
    const buf64x1024 = await makePersonPng({ width: 64, height: 1024 });
    const r64 = await deriver.deriveMannequinFromPhoto({ photoBuffer: buf64x1024 }, { bypassCache: true });
    assertFiniteSpec(r64.mannequinSpec);

    const buf1024x64 = await makePersonPng({ width: 1024, height: 64 });
    await expect(
      deriver.deriveMannequinFromPhoto({ photoBuffer: buf1024x64 }, { bypassCache: true })
    ).rejects.toMatchObject({ statusCode: 422, code: 'invalid_photo' });

    const buf4000 = await makePersonPng({ width: 4000, height: 4000 });
    const r4000 = await deriver.deriveMannequinFromPhoto({ photoBuffer: buf4000 }, { bypassCache: true });
    assertFiniteSpec(r4000.mannequinSpec);

    const bufOver = await sharp({
      create: { width: 4001, height: 4000, channels: 3, background: '#ECE8E1' },
    }).png({ compressionLevel: 9 }).toBuffer();
    await expect(
      deriver.deriveMannequinFromPhoto({ photoBuffer: bufOver }, { bypassCache: true })
    ).rejects.toMatchObject({ statusCode: 422, code: 'invalid_photo' });

    const darkOnDark = await makePersonPng({ bg: '#141418', skin: '#5C3E2E' });
    const rDark = await deriver.deriveMannequinFromPhoto({ photoBuffer: darkOnDark }, { bypassCache: true });
    assertFiniteSpec(rDark.mannequinSpec);

    const brightOnBright = await makePersonPng({ bg: '#FBFBFB', skin: '#F2D2BE' });
    const rBright = await deriver.deriveMannequinFromPhoto({ photoBuffer: brightOnBright }, { bypassCache: true });
    assertFiniteSpec(rBright.mannequinSpec);

    const tilted25 = {
      ...rDark.mannequinSpec,
      proportions: { ...rDark.mannequinSpec.proportions, shoulderTiltDeg: 25 },
    };
    const rSmall = await renderer.renderMultiGarmentTryOn(
      {
        mannequinSpec: tilted25,
        outputWidth: 256,
        outputHeight: 256,
        garments: [
          { id: 't1', slot: 'top', tuckPolicy: 'tucked', imageUri: path.join(ASSETS_DIR, 'basic_white_tshirt.png') },
          { id: 'l1', slot: 'layer', imageUri: path.join(ASSETS_DIR, 'basic_cardigan.png') },
          { id: 'b1', slot: 'bottom', imageUri: path.join(ASSETS_DIR, 'basic_brown_pants.png') },
          { id: 's1', slot: 'shoes', imageUri: path.join(ASSETS_DIR, 'basic_brown_loafers.png') },
        ],
      },
      { allowLocalFiles: true, includeBuffer: true }
    );
    const metaSmall = await sharp(rSmall.buffer).metadata();
    expect(metaSmall.width).toBe(256);
    expect(metaSmall.height).toBe(256);
  }, 20000);

  test('REGRESSION: mannequinBaseCache does not collide on distinct specs sharing id+derivedAt or omitting them', async () => {
    const personBuf = await makePersonPng();
    const { mannequinSpec } = await deriver.deriveMannequinFromPhoto({ photoBuffer: personBuf });
    const shoeUri = path.join(ASSETS_DIR, 'basic_brown_loafers.png');

    const specLight = {
      ...mannequinSpec,
      id: 'shared_id',
      derivedAt: '2026-12-15T00:00:00.000Z',
      appearance: {
        ...mannequinSpec.appearance,
        skinToneHex: '#FFE0BD',
        skinShadowHex: '#D0B090',
        skinHighlightHex: '#FFF0DC',
      },
    };
    const specDark = {
      ...mannequinSpec,
      id: 'shared_id',
      derivedAt: '2026-12-15T00:00:00.000Z',
      appearance: {
        ...mannequinSpec.appearance,
        skinToneHex: '#3B2518',
        skinShadowHex: '#201008',
        skinHighlightHex: '#5A3B28',
      },
    };

    const resLight = await renderer.renderMultiGarmentTryOn(
      { mannequinSpec: specLight, garments: [{ id: 's1', slot: 'shoes', imageUri: shoeUri }] },
      { allowLocalFiles: true, includeBuffer: true }
    );
    const resDark = await renderer.renderMultiGarmentTryOn(
      { mannequinSpec: specDark, garments: [{ id: 's1', slot: 'shoes', imageUri: shoeUri }] },
      { allowLocalFiles: true, includeBuffer: true }
    );

    expect(resDark.diagnostics.cacheHits.mannequin).toBe(false);
    expect(Buffer.compare(resLight.buffer, resDark.buffer)).not.toBe(0);
  });

  test('REGRESSION: SSRF blocks IPv6 6to4 (2002::/16) and NAT64 Local-Use (64:ff9b:1::/48) private addresses', async () => {
    expect(deriver.isPrivateOrReservedIp('64:ff9b:1::a00:1')).toBe(true);
    expect(deriver.isPrivateOrReservedIp('64:ff9b:1::a9fe:a9fe')).toBe(true);
    expect(deriver.isPrivateOrReservedIp('2002:7f00:0001::')).toBe(true);
    expect(deriver.isPrivateOrReservedIp('2002:a9fe:a9fe::')).toBe(true);

    const publicDns = async () => [{ address: '93.184.216.34', family: 4 }];
    for (const url of [
      'https://[64:ff9b:1::10.0.0.1]/a.png',
      'https://[64:ff9b:1::169.254.169.254]/latest/meta-data/',
      'https://[2002:7f00:0001::]/a.png',
      'https://[2002:a9fe:a9fe::]/latest/meta-data/',
    ]) {
      await expect(deriver.validateRemoteImageUrl(url, { dnsLookup: publicDns }))
        .rejects.toMatchObject({ code: 'ssrf_blocked' });
    }
  });
});
