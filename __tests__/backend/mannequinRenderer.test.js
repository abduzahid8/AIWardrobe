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

function makeTestSpec(overrides = {}) {
  const proportions = {
    silhouetteAspectRatio: 0.28,
    shoulderWidthRatio: 0.26,
    chestWidthRatio: 0.22,
    waistWidthRatio: 0.18,
    hipWidthRatio: 0.22,
    thighWidthRatio: 0.10,
    headHeightRatio: 0.135,
    torsoLengthRatio: 0.30,
    legLengthRatio: 0.44,
    armLengthRatio: 0.33,
    shoulderToHipRatio: 1.18,
    waistToHipRatio: 0.82,
    shoulderTiltDeg: 0,
    ...(overrides.proportions || {}),
  };
  return {
    schemaVersion: 'mannequin-spec/v1',
    id: overrides.id || 'mq_test_spec_1',
    sourcePhotoSha256: 'abc123',
    derivationMethod: 'cv_silhouette_v1',
    canvasWidth: 768,
    canvasHeight: 1024,
    genderPresentation: overrides.genderPresentation || 'male',
    bodyType: overrides.bodyType || 'average',
    pose: { type: 'front_standing', framing: 'full_body', facingAngleDeg: 0 },
    proportions,
    landmarks: overrides.landmarks || deriver.buildLandmarksFromProportions(proportions, 768, 1024),
    appearance: {
      skinToneHex: '#D8A98B',
      skinShadowHex: '#B6866B',
      skinHighlightHex: '#F0C7AC',
      undertone: 'warm',
      lightingLuma: 155,
      ...(overrides.appearance || {}),
    },
    estimatedMeasurementsCm: {
      heightCm: 178,
      shoulderWidthCm: 46.3,
      chestCm: 98,
      waistCm: 81,
      hipsCm: 96,
      torsoLengthCm: 53.4,
      armLengthCm: 58.7,
      inseamCm: 73,
      thighCm: 56,
    },
    confidence: {
      overall: 'high',
      score: 0.88,
      perZone: { shoulders: 'high', torso: 'high', waistHips: 'high', legs: 'high', skinTone: 'high' },
    },
    unknowns: [],
    derivedAt: '2026-12-15T12:00:00.000Z',
  };
}

describe('mannequinRenderer (sculpted studio SVG + contour-warped multi-item compositor)', () => {
  beforeEach(() => renderer.clearRendererCaches());

  test('renders sculpted studio mannequin SVG reflecting body proportions, cranial canon & skin tone', () => {
    const slimSpec = makeTestSpec({
      id: 'slim',
      bodyType: 'ectomorph',
      proportions: { shoulderWidthRatio: 0.21, waistWidthRatio: 0.14, hipWidthRatio: 0.19 },
      appearance: { skinToneHex: '#F1C6B1', skinShadowHex: '#CFA18B', skinHighlightHex: '#FFE0CF' },
    });
    const broadSpec = makeTestSpec({
      id: 'broad',
      bodyType: 'endomorph',
      proportions: { shoulderWidthRatio: 0.31, waistWidthRatio: 0.26, hipWidthRatio: 0.28, headHeightRatio: 0.08 },
      appearance: { skinToneHex: '#7B4E35', skinShadowHex: '#59341F', skinHighlightHex: '#9C6A4E' },
    });

    const svgSlim = renderer.renderMannequinSvg(slimSpec, 768, 1024);
    const svgBroad = renderer.renderMannequinSvg(broadSpec, 768, 1024);
    const svgCuffMode = renderer.renderMannequinSvg(slimSpec, 768, 1024, { armMode: 'cuff_hands_only' });

    expect(svgSlim).toContain('#F1C6B1');
    expect(svgBroad).toContain('#7B4E35');
    expect(svgSlim).not.toEqual(svgBroad);
    // Unified studio body & head clipping masks for volumetric shading
    expect(svgSlim).toContain('id="bodyClip"');
    expect(svgSlim).toContain('id="headClip"');
    expect(svgSlim).toContain('id="leftArmClip"');
    // Cuff-hands-only mode hides bare upper arms so they never poke through jacket armpits
    expect(svgCuffMode).not.toContain('id="leftArmClip"');

    // Broad build with tiny raw headHeightRatio is protected against pinhead collapse
    const broadAnat = renderer.computeMannequinAnatomy(broadSpec, 768, 1024);
    expect(broadAnat.headH / broadAnat.figH).toBeGreaterThanOrEqual(0.12);
    expect(broadAnat.headRx).toBeGreaterThanOrEqual(34);
  });

  test('layers 4 real bundled garments in strict z-order and populates LRU caches', async () => {
    const spec = makeTestSpec();
    const garments = [
      { id: 'layer', slot: 'layer', imageUri: path.join(ASSETS_DIR, 'basic_cardigan.png') },
      { id: 'shoes', slot: 'shoes', imageUri: path.join(ASSETS_DIR, 'basic_brown_loafers.png') },
      { id: 'top', slot: 'top', imageUri: path.join(ASSETS_DIR, 'basic_white_tshirt.png') },
      { id: 'bottom', slot: 'bottom', imageUri: path.join(ASSETS_DIR, 'basic_brown_pants.png') },
    ];

    const cold = await renderer.renderMultiGarmentTryOn(
      { mannequinSpec: spec, garments },
      { allowLocalFiles: true }
    );
    expect(cold.success).toBe(true);
    expect(cold.width).toBe(768);
    expect(cold.height).toBe(1024);
    expect(cold.zOrder).toEqual(['shoes', 'bottom', 'top', 'layer']);
    expect(cold.diagnostics.cacheHits.mannequin).toBe(false);
    expect(cold.diagnostics.cacheHits.garments).toBe(0);

    const pngBuf = Buffer.from(cold.resultImage.split(',')[1], 'base64');
    const meta = await sharp(pngBuf).metadata();
    expect(meta.width).toBe(768);
    expect(meta.height).toBe(1024);

    const warm = await renderer.renderMultiGarmentTryOn(
      { mannequinSpec: spec, garments },
      { allowLocalFiles: true }
    );
    expect(warm.diagnostics.cacheHits.mannequin).toBe(true);
    expect(warm.diagnostics.cacheHits.garments).toBe(4);
  });

  test('handles tucked top policy under bottom waistband with clippedBy metadata', async () => {
    const spec = makeTestSpec();
    const res = await renderer.renderMultiGarmentTryOn(
      {
        mannequinSpec: spec,
        garments: [
          { id: 'top', slot: 'top', tuckPolicy: 'tucked', imageUri: path.join(ASSETS_DIR, 'basic_polo_navy.png') },
          { id: 'bottom', slot: 'bottom', imageUri: path.join(ASSETS_DIR, 'basic_white_trousers.png') },
        ],
      },
      { allowLocalFiles: true }
    );

    expect(res.zOrder).toEqual(['top', 'bottom']);
    const topPlacement = res.placements.find((p) => p.slot === 'top');
    expect(topPlacement.clippedBy).toContain('bottom_waist_tuck');
  });

  test('body-fitted contour warping produces visibly distinct dressed silhouettes for slim vs curvy vs endomorph specs', async () => {
    const slimSpec = makeTestSpec({
      id: 'slim_warp',
      bodyType: 'ectomorph',
      genderPresentation: 'male',
      proportions: { shoulderWidthRatio: 0.22, chestWidthRatio: 0.19, waistWidthRatio: 0.15, hipWidthRatio: 0.185, thighWidthRatio: 0.085 },
    });
    const curvySpec = makeTestSpec({
      id: 'curvy_warp',
      bodyType: 'hourglass',
      genderPresentation: 'female',
      proportions: { shoulderWidthRatio: 0.24, chestWidthRatio: 0.22, waistWidthRatio: 0.155, hipWidthRatio: 0.275, thighWidthRatio: 0.12 },
    });
    const endoSpec = makeTestSpec({
      id: 'endo_warp',
      bodyType: 'endomorph',
      genderPresentation: 'male',
      proportions: { shoulderWidthRatio: 0.31, chestWidthRatio: 0.285, waistWidthRatio: 0.27, hipWidthRatio: 0.285, thighWidthRatio: 0.13 },
    });

    const outfit = [
      { id: 't1', slot: 'top', subCategory: 'polo', imageUri: path.join(ASSETS_DIR, 'basic_polo_navy.png') },
      { id: 'b1', slot: 'bottom', subCategory: 'trousers', imageUri: path.join(ASSETS_DIR, 'basic_brown_pants.png') },
    ];

    const [rSlim, rCurvy, rEndo] = await Promise.all([
      renderer.renderMultiGarmentTryOn({ mannequinSpec: slimSpec, garments: outfit }, { allowLocalFiles: true, includeBuffer: true }),
      renderer.renderMultiGarmentTryOn({ mannequinSpec: curvySpec, garments: outfit }, { allowLocalFiles: true, includeBuffer: true }),
      renderer.renderMultiGarmentTryOn({ mannequinSpec: endoSpec, garments: outfit }, { allowLocalFiles: true, includeBuffer: true }),
    ]);

    // Measure rendered dark garment span at hip row (~51% height) across the 3 bodies
    const measureDarkSpanAtY = async (pngBuf, yFrac) => {
      const { data, info } = await sharp(pngBuf).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
      const y = Math.round(info.height * yFrac);
      let minX = info.width;
      let maxX = -1;
      for (let x = 0; x < info.width; x++) {
        const i = (y * info.width + x) * 4;
        const luma = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
        // Garment trousers/polo are significantly darker than light studio background (>225)
        if (luma < 175) {
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
        }
      }
      return maxX > minX ? maxX - minX + 1 : 0;
    };

    const slimHipSpan = await measureDarkSpanAtY(rSlim.buffer, 0.52);
    const curvyHipSpan = await measureDarkSpanAtY(rCurvy.buffer, 0.52);
    const endoWaistSpan = await measureDarkSpanAtY(rEndo.buffer, 0.42);
    const slimWaistSpan = await measureDarkSpanAtY(rSlim.buffer, 0.42);

    expect(curvyHipSpan).toBeGreaterThan(slimHipSpan + 35);
    expect(endoWaistSpan).toBeGreaterThan(slimWaistSpan + 35);
  });

  test('anchors coats/layers below chin (no collar-head collision) and preserves white tee opacity', async () => {
    const spec = makeTestSpec({
      id: 'collar_check',
      bodyType: 'endomorph',
      proportions: { shoulderWidthRatio: 0.30, chestWidthRatio: 0.28, waistWidthRatio: 0.26, hipWidthRatio: 0.27 },
    });
    const anatomy = renderer.computeMannequinAnatomy(spec, 768, 1024);

    // Tall-collar coat placement must stay strictly below chin
    const coatPrep = await renderer.prepareGarmentCutout(
      { id: 'card', slot: 'layer', subCategory: 'coat', name: 'Overcoat', imageUri: path.join(ASSETS_DIR, 'basic_cardigan.png') },
      { allowLocalFiles: true }
    );
    const placement = renderer.computeGarmentPlacement(
      { id: 'card', slot: 'layer', subCategory: 'coat', name: 'Overcoat' },
      coatPrep.metrics,
      spec,
      768,
      1024
    );
    expect(placement.targetBox.y).toBeGreaterThan(anatomy.chin.y + 4);

    // White-on-white t-shirt cutout retains solid torso (>55% opaque area inside trimmed bbox)
    const teePrep = await renderer.prepareGarmentCutout(
      { id: 'wtee', slot: 'top', subCategory: 't-shirt', imageUri: path.join(ASSETS_DIR, 'basic_white_tshirt.png') },
      { allowLocalFiles: true }
    );
    const { data, info } = await sharp(teePrep.buffer).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
    let opaquePx = 0;
    for (let i = 3; i < data.length; i += 4) if (data[i] >= 128) opaquePx++;
    expect(opaquePx / (info.width * info.height)).toBeGreaterThan(0.55);
    expect(teePrep.metrics.sleeves.type).toBe('short');
  });

  test('cleans studio drop shadow without white halos on dark garments and detects single side-profile shoes', async () => {
    // Dark blazer with baked-in studio drop shadow on off-white backdrop
    const blazerSvg = `<svg xmlns="http://www.w3.org/2000/svg" width="240" height="320">
      <rect width="240" height="320" fill="#F4F1EE"/>
      <!-- Simulated baked-in studio drop shadow right & bottom -->
      <rect x="46" y="46" width="154" height="222" rx="14" fill="#DDD9D5"/>
      <!-- Dark navy blazer torso + separated sleeves -->
      <rect x="68" y="42" width="104" height="218" rx="8" fill="#1A2233"/>
      <rect x="40" y="54" width="24" height="190" rx="6" fill="#1A2233"/>
      <rect x="176" y="54" width="24" height="190" rx="6" fill="#1A2233"/>
    </svg>`;
    const blazerJpeg = await sharp(Buffer.from(blazerSvg)).jpeg({ quality: 90 }).toBuffer();
    const prepBlazer = await renderer.prepareGarmentCutout({
      id: 'dark-blazer',
      slot: 'layer',
      subCategory: 'blazer',
      imageUri: `data:image/jpeg;base64,${blazerJpeg.toString('base64')}`,
    });

    expect(prepBlazer.metrics.sleeves.type).toBe('long');
    expect(prepBlazer.metrics.sleeves.leftCuff.yFrac).toBeGreaterThan(0.75);

    // Verify bottom hem row has zero bright white halo pixels (luma > 180)
    const { data, info } = await sharp(prepBlazer.buffer).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
    let brightHaloPx = 0;
    let solidBottomPx = 0;
    for (let y = info.height - 6; y < info.height; y++) {
      for (let x = 0; x < info.width; x++) {
        const idx = (y * info.width + x) * 4;
        if (data[idx + 3] >= 120) {
          solidBottomPx++;
          const luma = 0.299 * data[idx] + 0.587 * data[idx + 1] + 0.114 * data[idx + 2];
          if (luma > 180) brightHaloPx++;
        }
      }
    }
    expect(solidBottomPx).toBeGreaterThan(20);
    expect(brightHaloPx).toBe(0);

    // Single side-profile dark leather shoe with low ankle opening is detected as isSingleShoe
    const shoeSvg = `<svg xmlns="http://www.w3.org/2000/svg" width="320" height="200">
      <rect width="320" height="200" fill="#F3F0EC"/>
      <path d="M 30 95 L 40 155 L 290 155 Q 295 130 225 118 L 155 88 Q 130 105 90 105 Q 52 105 30 95 Z" fill="#1C1A19"/>
    </svg>`;
    const shoeJpeg = await sharp(Buffer.from(shoeSvg)).jpeg({ quality: 92 }).toBuffer();
    const prepShoe = await renderer.prepareGarmentCutout({
      id: 'dark-oxford',
      slot: 'shoes',
      imageUri: `data:image/jpeg;base64,${shoeJpeg.toString('base64')}`,
    });
    expect(prepShoe.metrics.isSingleShoe).toBe(true);
    expect(prepShoe.singleShoeBuffer).toBeInstanceOf(Buffer);
  });

  test('supports single-garment (top-only, bottom-only, dress-only) and 2-piece outfits cleanly', async () => {
    const spec = makeTestSpec();
    const singleTop = await renderer.renderMultiGarmentTryOn(
      { mannequinSpec: spec, garments: [{ id: 't', slot: 'top', imageUri: path.join(ASSETS_DIR, 'basic_white_tshirt.png') }] },
      { allowLocalFiles: true }
    );
    expect(singleTop.success).toBe(true);
    expect(singleTop.zOrder).toEqual(['top']);

    const singleBottom = await renderer.renderMultiGarmentTryOn(
      { mannequinSpec: spec, garments: [{ id: 'b', slot: 'bottom', imageUri: path.join(ASSETS_DIR, 'basic_brown_pants.png') }] },
      { allowLocalFiles: true }
    );
    expect(singleBottom.success).toBe(true);
    expect(singleBottom.zOrder).toEqual(['bottom']);

    const twoPiece = await renderer.renderMultiGarmentTryOn(
      {
        mannequinSpec: spec,
        garments: [
          { id: 't', slot: 'top', imageUri: path.join(ASSETS_DIR, 'basic_white_tshirt.png') },
          { id: 'b', slot: 'bottom', imageUri: path.join(ASSETS_DIR, 'basic_brown_pants.png') },
        ],
      },
      { allowLocalFiles: true }
    );
    expect(twoPiece.success).toBe(true);
    expect(twoPiece.zOrder).toEqual(['bottom', 'top']);
  });

  test('sanitizes studio background JPEG and strips model head above collar', async () => {
    const modelSvg = `<svg xmlns="http://www.w3.org/2000/svg" width="240" height="320">
      <rect width="240" height="320" fill="#F5F5F5"/>
      <!-- Simulated model head + neck -->
      <ellipse cx="120" cy="42" rx="22" ry="28" fill="#D9A78A"/>
      <rect x="110" y="66" width="20" height="16" fill="#D9A78A"/>
      <!-- Shirt below collar -->
      <polygon points="95,82 55,96 42,155 68,158 72,275 168,275 172,158 198,155 185,96 145,82" fill="#1F3A5F"/>
    </svg>`;
    const jpegBuf = await sharp(Buffer.from(modelSvg)).jpeg({ quality: 92 }).toBuffer();
    const dataUri = `data:image/jpeg;base64,${jpegBuf.toString('base64')}`;

    const prep = await renderer.prepareGarmentCutout({ id: 'model-shirt', slot: 'top', imageUri: dataUri });
    expect(prep.usedExistingAlpha).toBe(false);
    expect(prep.modelHeadStripped).toBe(true);
    expect(prep.metrics.trimH).toBeLessThan(215);
  });

  test('blocks private/loopback/metadata SSRF URLs and disables local files by default', async () => {
    await expect(
      renderer.prepareGarmentCutout({ id: 'bad1', slot: 'top', imageUri: 'http://127.0.0.1/x.png' })
    ).rejects.toThrow();

    await expect(
      renderer.prepareGarmentCutout({ id: 'bad2', slot: 'top', imageUri: 'https://169.254.169.254/latest' })
    ).rejects.toThrow();

    await expect(
      renderer.prepareGarmentCutout({ id: 'bad3', slot: 'top', imageUri: path.join(ASSETS_DIR, 'basic_white_tshirt.png') })
    ).rejects.toThrow();
  });
});
