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

async function buildPersonBuffer({
  width = 240,
  height = 360,
  shoulderHalf = 36,
  chestHalf = 30,
  waistHalf = 22,
  hipHalf = 30,
  armGap = 0,
  armSpread = 0,
  shoulderTiltPx = 0,
  skinHex = '#D7A384',
  bgSvg = '<rect width="100%" height="100%" fill="#ECE8E1"/>',
  shirtColor = '#2F3E4E',
  pantsColor = '#343A40',
  upperBodyOnly = false,
} = {}) {
  const cx = width / 2;
  const yTop = upperBodyOnly ? 32 : 24;
  const fullH = upperBodyOnly ? 520 : 310;
  const headR = Math.round(fullH * 0.055);
  const neckY = yTop + headR * 2 + 12;
  const shY = neckY + 12;
  const lShY = shY - shoulderTiltPx;
  const rShY = shY + shoulderTiltPx;
  const chestY = yTop + Math.round(fullH * 0.28);
  const waistY = yTop + Math.round(fullH * 0.40);
  const hipY = yTop + Math.round(fullH * 0.51);
  const ankleY = yTop + Math.round(fullH * 0.90);

  const armOffset = armGap > 0 ? armGap : 2;
  const armOuter = shoulderHalf + 9 + armSpread;
  const elbowX = armOuter + armSpread * 0.5;
  const wristY = yTop + Math.round(fullH * 0.54);

  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}">
    ${bgSvg}
    <ellipse cx="${cx}" cy="${yTop + headR}" rx="${Math.round(headR * 0.78)}" ry="${headR}" fill="${skinHex}"/>
    <rect x="${cx - 9}" y="${yTop + headR * 2 - 4}" width="18" height="22" fill="${skinHex}"/>
    <!-- Arms -->
    <polygon points="${cx - shoulderHalf},${lShY + 2} ${cx - armOuter},${lShY + 10} ${cx - elbowX},${waistY} ${cx - hipHalf - armOffset - 6},${wristY} ${cx - hipHalf - armOffset + 4},${wristY} ${cx - chestHalf - armOffset},${waistY} ${cx - shoulderHalf + 4},${lShY + 28}" fill="${shirtColor}"/>
    <polygon points="${cx + shoulderHalf},${rShY + 2} ${cx + armOuter},${rShY + 10} ${cx + elbowX},${waistY} ${cx + hipHalf + armOffset + 6},${wristY} ${cx + hipHalf + armOffset - 4},${wristY} ${cx + chestHalf + armOffset},${waistY} ${cx + shoulderHalf - 4},${rShY + 28}" fill="${shirtColor}"/>
    <!-- Torso -->
    <polygon points="${cx - 11},${neckY} ${cx - shoulderHalf},${lShY} ${cx - chestHalf},${chestY} ${cx - waistHalf},${waistY} ${cx + waistHalf},${waistY} ${cx + chestHalf},${chestY} ${cx + shoulderHalf},${rShY} ${cx + 11},${neckY}" fill="${shirtColor}"/>
    <!-- Pants / Legs -->
    <polygon points="${cx - waistHalf},${waistY} ${cx - hipHalf},${hipY} ${cx - hipHalf + 7},${ankleY} ${cx - 5},${ankleY} ${cx},${hipY + 14} ${cx + 5},${ankleY} ${cx + hipHalf - 7},${ankleY} ${cx + hipHalf},${hipY} ${cx + waistHalf},${waistY}" fill="${pantsColor}"/>
  </svg>`;

  return sharp(Buffer.from(svg)).png().toBuffer();
}

describe('mannequinDeriver (pure Node CV + proportion extraction)', () => {
  beforeEach(() => deriver.clearDerivationCache());

  test('distinguishes ectomorph vs mesomorph vs hourglass vs pear builds', async () => {
    const slimBuf = await buildPersonBuffer({ shoulderHalf: 33, chestHalf: 27, waistHalf: 21, hipHalf: 27, armGap: 6 });
    const broadBuf = await buildPersonBuffer({ shoulderHalf: 48, chestHalf: 40, waistHalf: 31, hipHalf: 35, armGap: 6 });
    const hourglassBuf = await buildPersonBuffer({ shoulderHalf: 39, chestHalf: 34, waistHalf: 23, hipHalf: 39, armGap: 6 });
    const pearBuf = await buildPersonBuffer({ shoulderHalf: 32, chestHalf: 29, waistHalf: 26, hipHalf: 41, armGap: 6 });

    const [slim, broad, hourglass, pear] = await Promise.all([
      deriver.deriveMannequinFromPhoto({ photoBuffer: slimBuf }),
      deriver.deriveMannequinFromPhoto({ photoBuffer: broadBuf }),
      deriver.deriveMannequinFromPhoto({ photoBuffer: hourglassBuf }),
      deriver.deriveMannequinFromPhoto({ photoBuffer: pearBuf }),
    ]);

    expect(broad.mannequinSpec.proportions.shoulderWidthRatio)
      .toBeGreaterThan(slim.mannequinSpec.proportions.shoulderWidthRatio + 0.04);
    expect(slim.mannequinSpec.bodyType).toBe('ectomorph');
    expect(broad.mannequinSpec.bodyType).toBe('mesomorph');
    expect(hourglass.mannequinSpec.bodyType).toBe('hourglass');
    expect(pear.mannequinSpec.bodyType).toBe('pear');
    expect(hourglass.mannequinSpec.proportions.waistToHipRatio).toBeLessThan(0.79);
    expect(pear.mannequinSpec.proportions.shoulderToHipRatio).toBeLessThan(0.95);
  });

  test('separates arm-torso gaps / akimbo arms so waist does not inflate to elbow span', async () => {
    const flushArms = await buildPersonBuffer({ shoulderHalf: 37, chestHalf: 31, waistHalf: 23, hipHalf: 31, armGap: 6 });
    const wideAkimbo = await buildPersonBuffer({
      shoulderHalf: 37,
      chestHalf: 31,
      waistHalf: 23,
      hipHalf: 31,
      armGap: 18,
      armSpread: 16,
    });

    const [r1, r2] = await Promise.all([
      deriver.deriveMannequinFromPhoto({ photoBuffer: flushArms }),
      deriver.deriveMannequinFromPhoto({ photoBuffer: wideAkimbo }),
    ]);

    expect(Math.abs(r2.mannequinSpec.proportions.waistWidthRatio - r1.mannequinSpec.proportions.waistWidthRatio))
      .toBeLessThan(0.03);
  });

  test('detects upper_body framing, sets legs confidence low, and avoids ratio inflation', async () => {
    const upperBuf = await buildPersonBuffer({
      width: 240,
      height: 300,
      shoulderHalf: 58,
      chestHalf: 46,
      waistHalf: 35,
      hipHalf: 46,
      upperBodyOnly: true,
    });

    const res = await deriver.deriveMannequinFromPhoto({ photoBuffer: upperBuf });
    expect(res.mannequinSpec.pose.framing).toBe('upper_body');
    expect(res.mannequinSpec.pose.type).toBe('upper_body_only');
    expect(res.mannequinSpec.unknowns).toContain('lower_legs_cropped');
    expect(res.mannequinSpec.confidence.perZone.legs).toBe('low');
    expect(res.mannequinSpec.proportions.shoulderWidthRatio).toBeLessThan(0.32);
  });

  test('preserves dark clothing on split-tone background and extracts skin tone + shoulder tilt', async () => {
    const splitBg = `
      <rect width="240" height="220" fill="#ECEAE4"/>
      <rect y="220" width="240" height="140" fill="#2A2B2E"/>
    `;
    const buf = await buildPersonBuffer({
      bgSvg: splitBg,
      shirtColor: '#1F2329',
      pantsColor: '#191B20',
      skinHex: '#8D5534',
      shoulderTiltPx: 6,
      armGap: 6,
    });

    const res = await deriver.deriveMannequinFromPhoto({ photoBuffer: buf });
    expect(res.mannequinSpec.pose.framing).toBe('full_body');
    expect(res.mannequinSpec.proportions.shoulderTiltDeg).toBeGreaterThan(2);
    expect(res.mannequinSpec.appearance.skinToneHex).not.toBe('#D8C8B8');
    expect(res.mannequinSpec.confidence.perZone.skinTone).not.toBe('low');
  });

  test('supports VLM semantic fusion and falls back cleanly on VLM failure', async () => {
    const buf = await buildPersonBuffer({ shoulderHalf: 40, chestHalf: 34, waistHalf: 26, hipHalf: 33, armGap: 6 });

    const okRouter = {
      analyzeImage: async () => ({
        text: JSON.stringify({
          genderPresentation: 'male',
          bodyType: 'mesomorph',
          poseType: 'front_standing',
          framing: 'full_body',
          occlusionNotes: ['loose_jacket_drape'],
          estimatedRatios: { shoulderWidthRatio: 0.27, waistWidthRatio: 0.19 },
        }),
      }),
    };

    const fused = await deriver.deriveMannequinFromPhoto({ photoBuffer: buf, useVlmRefinement: true }, { aiRouter: okRouter, bypassCache: true });
    expect(fused.mannequinSpec.derivationMethod).toBe('cv_plus_vlm_v1');
    expect(fused.mannequinSpec.unknowns).toContain('loose_jacket_drape');

    const failingRouter = {
      analyzeImage: async () => {
        throw new Error('provider_down');
      },
    };
    const fallback = await deriver.deriveMannequinFromPhoto({ photoBuffer: buf, useVlmRefinement: true }, { aiRouter: failingRouter, bypassCache: true });
    expect(fallback.mannequinSpec.derivationMethod).toBe('cv_silhouette_v1');
  });

  test('accurately extracts fair skin despite dark brown hair bangs and preserves deep skin tones', async () => {
    const hexLuma = (hex) => {
      const r = parseInt(hex.slice(1, 3), 16);
      const g = parseInt(hex.slice(3, 5), 16);
      const b = parseInt(hex.slice(5, 7), 16);
      return 0.299 * r + 0.587 * g + 0.114 * b;
    };

    // Fair face with heavy brown hair bangs covering the top 45% of the head oval
    const fairWithBangsSvg = `<svg xmlns="http://www.w3.org/2000/svg" width="240" height="360">
      <rect width="100%" height="100%" fill="#F2EA55"/>
      <ellipse cx="120" cy="41" rx="15" ry="19" fill="#F2D0C8"/>
      <path d="M 103 37 Q 103 19 120 19 Q 137 19 137 37 L 135 34 L 105 34 Z" fill="#6E4730"/>
      <rect x="112" y="58" width="16" height="16" fill="#F2D0C8"/>
      <polygon points="109,72 86,82 92,112 98,148 142,148 148,112 154,82 131,72" fill="#445566"/>
      <polygon points="98,148 92,182 98,302 115,302 120,196 125,302 142,302 148,182 142,148" fill="#303840"/>
    </svg>`;
    const fairBuf = await sharp(Buffer.from(fairWithBangsSvg)).png().toBuffer();

    const deepBuf = await buildPersonBuffer({
      skinHex: '#6E4632',
      armGap: 6,
    });

    const [fairRes, deepRes] = await Promise.all([
      deriver.deriveMannequinFromPhoto({ photoBuffer: fairBuf }, { bypassCache: true }),
      deriver.deriveMannequinFromPhoto({ photoBuffer: deepBuf }, { bypassCache: true }),
    ]);

    expect(hexLuma(fairRes.mannequinSpec.appearance.skinToneHex)).toBeGreaterThan(185);
    expect(hexLuma(deepRes.mannequinSpec.appearance.skinToneHex)).toBeLessThan(125);
    expect(hexLuma(deepRes.mannequinSpec.appearance.skinToneHex)).toBeGreaterThan(55);
  });

  test('bounds shoulder tilt landmarks symmetrically (<= 0.012 normalized Y diff) and maintains cranial head canon on broad torsos', async () => {
    const steepTiltBroad = await buildPersonBuffer({
      shoulderHalf: 48,
      chestHalf: 42,
      waistHalf: 34,
      hipHalf: 38,
      armGap: 6,
      shoulderTiltPx: 14,
    });

    const res = await deriver.deriveMannequinFromPhoto({ photoBuffer: steepTiltBroad }, { bypassCache: true });
    const { landmarks, proportions } = res.mannequinSpec;
    const shoulderDy = Math.abs(landmarks.rightShoulder.y - landmarks.leftShoulder.y);
    const headCanvasH = landmarks.chin.y - landmarks.crown.y;

    expect(shoulderDy).toBeLessThanOrEqual(0.012);
    expect(Math.abs(proportions.shoulderTiltDeg)).toBeLessThanOrEqual(3.0);
    expect(proportions.headHeightRatio).toBeGreaterThanOrEqual(0.128);
    expect(proportions.headHeightRatio).toBeLessThanOrEqual(0.146);
    expect(headCanvasH).toBeGreaterThanOrEqual(0.112);
    expect(landmarks.leftShoulder.y).toBeGreaterThan(landmarks.neckBase.y);
    expect(landmarks.rightShoulder.y).toBeGreaterThan(landmarks.neckBase.y);
  });

  test('strips flush bare arms beside a clothed curvy torso so waist taper is preserved', async () => {
    const bareArmHourglassSvg = `<svg xmlns="http://www.w3.org/2000/svg" width="240" height="360">
      <rect width="100%" height="100%" fill="#ECE8E1"/>
      <ellipse cx="120" cy="41" rx="14" ry="18" fill="#E2A487"/>
      <rect x="112" y="57" width="16" height="16" fill="#E2A487"/>
      <!-- Bare arms resting flush against clothed waist/hips -->
      <rect x="64" y="84" width="14" height="118" rx="6" fill="#E2A487"/>
      <rect x="162" y="84" width="14" height="118" rx="6" fill="#E2A487"/>
      <!-- Clothed curvy hourglass dress/swimsuit -->
      <polygon points="109,72 78,84 82,114 94,148 80,182 86,302 115,302 120,202 125,302 154,302 160,182 146,148 158,114 162,84 131,72" fill="#8B1E2B"/>
    </svg>`;
    const buf = await sharp(Buffer.from(bareArmHourglassSvg)).png().toBuffer();

    const res = await deriver.deriveMannequinFromPhoto({ photoBuffer: buf }, { bypassCache: true });
    expect(res.mannequinSpec.proportions.waistToHipRatio).toBeLessThan(0.82);
  });
});
