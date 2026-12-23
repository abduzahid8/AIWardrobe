import {
  analyzeFrameQuality,
  colorHexDistance,
  dHashHammingDistance,
  selectDistinctSharpKeyframes,
  spatialRgbDistance,
} from '../../src/services/videoFrameQuality';

const jpegJs = require('jpeg-js') as {
  encode: (img: { width: number; height: number; data: Uint8Array }, quality: number) => { data: Uint8Array };
};

function encodeRgbaToJpegBase64(width: number, height: number, draw: (x: number, y: number) => [number, number, number]): string {
  const data = new Uint8Array(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const [r, g, b] = draw(x, y);
      const idx = (y * width + x) * 4;
      data[idx] = r;
      data[idx + 1] = g;
      data[idx + 2] = b;
      data[idx + 3] = 255;
    }
  }
  const encoded = jpegJs.encode({ width, height, data }, 90);
  return Buffer.from(encoded.data).toString('base64');
}

function makeSharpGarmentJpeg(
  baseColor: [number, number, number],
  stripeColor: [number, number, number],
  xShift = 0,
  stripeWidth = 6
): string {
  return encodeRgbaToJpegBase64(72, 72, (x, y) => {
    const sx = x - xShift;
    const inGarment = sx >= 16 && sx <= 56 && y >= 10 && y <= 62;
    if (!inGarment) return [242, 242, 242];
    const isStripe = Math.floor((sx + y) / stripeWidth) % 2 === 0;
    return isStripe ? stripeColor : baseColor;
  });
}

function makeBlurryFrameJpeg(baseColor: [number, number, number]): string {
  return encodeRgbaToJpegBase64(72, 72, (x, y) => {
    // Smooth low-frequency smear across horizontal pan (no crisp edges)
    const t = Math.sin((x / 72) * Math.PI) * 0.5 + 0.5;
    const v = Math.cos((y / 72) * Math.PI) * 10;
    return [
      Math.max(0, Math.min(255, Math.round(baseColor[0] * 0.6 + 90 * t + v))),
      Math.max(0, Math.min(255, Math.round(baseColor[1] * 0.6 + 90 * t + v))),
      Math.max(0, Math.min(255, Math.round(baseColor[2] * 0.6 + 90 * t + v))),
    ];
  });
}

describe('videoFrameQuality', () => {
  it('decodes real JPEGs and computes 64-bit dHash, 3x3 spatial RGB, sharpness, and dominant colorHex', () => {
    const redShirtSharp = makeSharpGarmentJpeg([200, 30, 35], [220, 45, 50]);
    const navyShirtSharp = makeSharpGarmentJpeg([22, 42, 82], [22, 42, 82]);
    const blurryWhip = makeBlurryFrameJpeg([150, 150, 150]);

    const redMetrics = analyzeFrameQuality(redShirtSharp);
    const navyMetrics = analyzeFrameQuality(navyShirtSharp);
    const blurryMetrics = analyzeFrameQuality(blurryWhip);

    expect(redMetrics.decodedFromJpeg).toBe(true);
    expect(redMetrics.dHash).toMatch(/^[0-9a-f]{16}$/);
    expect(redMetrics.spatialRgb).toHaveLength(27);
    expect(redMetrics.spatialRgb.every(v => v >= 0 && v <= 1)).toBe(true);
    expect(redMetrics.sharpness).toBeGreaterThan(blurryMetrics.sharpness * 3);

    // Dominant colors reflect actual interior pixels
    expect(colorHexDistance(redMetrics.dominantColorHex, '#C8282B')).toBeLessThan(70);
    expect(colorHexDistance(navyMetrics.dominantColorHex, '#162A52')).toBeLessThan(60);

    // Distinct scenes have larger spatial/hash distance than identical scenes
    expect(dHashHammingDistance(redMetrics.dHash, redMetrics.dHash)).toBe(0);
    expect(spatialRgbDistance(redMetrics.spatialRgb, navyMetrics.spatialRgb)).toBeGreaterThan(0.12);
  });

  it('handles synthetic / mocked non-JPEG base64 strings safely via lightweight fallback', () => {
    const a1 = analyzeFrameQuality('mock-frame-alpha');
    const a2 = analyzeFrameQuality('mock-frame-alpha');
    const b1 = analyzeFrameQuality('mock-frame-beta');

    expect(a1.decodedFromJpeg).toBe(false);
    expect(a1.dHash).toBe(a2.dHash);
    expect(dHashHammingDistance(a1.dHash, a2.dHash)).toBe(0);
    expect(a1.dHash).not.toBe(b1.dHash);
    expect(a1.dominantColorHex).toMatch(/^#[0-9A-F]{6}$/);
    expect(a1.spatialRgb).toHaveLength(27);
  });

  it('clusters consecutive stationary frames and picks the sharpest frame per stationary group', () => {
    const drawSectionA = (x: number, y: number): [number, number, number] => {
      const inBox = x >= 18 && x <= 54 && y >= 14 && y <= 58;
      if (!inBox) return [240, 240, 240];
      return (x + y) % 6 < 3 ? [20, 45, 110] : [70, 110, 185];
    };
    const sharpSectionA = encodeRgbaToJpegBase64(72, 72, drawSectionA);
    const softSectionA = encodeRgbaToJpegBase64(72, 72, (x, y) => {
      let r = 0;
      let g = 0;
      let b = 0;
      let count = 0;
      for (let dy = -2; dy <= 2; dy++) {
        for (let dx = -2; dx <= 2; dx++) {
          const sx = Math.max(0, Math.min(71, x + dx));
          const sy = Math.max(0, Math.min(71, y + dy));
          const [pr, pg, pb] = drawSectionA(sx, sy);
          r += pr;
          g += pg;
          b += pb;
          count++;
        }
      }
      return [Math.round(r / count), Math.round(g / count), Math.round(b / count)];
    });
    const sharpSectionB = encodeRgbaToJpegBase64(72, 72, (x, y) => {
      // Completely different upper-right diagonal red/white layout
      if (x > y && x >= 12 && y <= 54) return x % 5 < 2 ? [210, 35, 35] : [250, 245, 245];
      return [30, 30, 30];
    });

    const frames = [
      { timeMs: 1000, base64: softSectionA },
      { timeMs: 2000, base64: sharpSectionA },
      { timeMs: 3000, base64: softSectionA },
      { timeMs: 4000, base64: sharpSectionB },
      { timeMs: 5000, base64: sharpSectionB },
    ];

    const selected = selectDistinctSharpKeyframes(frames, { duplicateHammingThreshold: 12 });
    expect(selected).toHaveLength(2);
    expect(selected[0].timeMs).toBe(2000); // sharpest from cluster A
    expect(selected[1].timeMs).toBe(4000); // sharpest/first from cluster B
  });

  it('drops blurry whip-pan frames between sharp closet sections', () => {
    const section1 = makeSharpGarmentJpeg([25, 45, 95], [240, 240, 240], -6, 5);
    const whipBlur = makeBlurryFrameJpeg([140, 140, 140]);
    const section2 = makeSharpGarmentJpeg([190, 40, 40], [20, 20, 20], 8, 5);

    const frames = [
      { timeMs: 1000, base64: section1 },
      { timeMs: 2000, base64: section1 },
      { timeMs: 3000, base64: whipBlur },
      { timeMs: 4000, base64: section2 },
      { timeMs: 5000, base64: section2 },
    ];

    const selected = selectDistinctSharpKeyframes(frames);
    expect(selected.map(k => k.timeMs)).toEqual([1000, 4000]);
  });

  it('preserves full timeline coverage up to maxKeyframes (default 16)', () => {
    // 24 distinct high-contrast synthetic JPEG scenes across 24 seconds
    const frames = Array.from({ length: 24 }, (_, idx) => {
      const b64 = encodeRgbaToJpegBase64(72, 72, (x, y) => {
        const band = ((x + idx * 7) % 24) < 12;
        const topHalf = y < 24 + (idx % 3) * 10;
        if (band && topHalf) return [(idx * 29) % 200 + 40, 30, 30];
        if (!band && !topHalf) return [30, (idx * 37) % 200 + 40, 180];
        return [240, 240, 240];
      });
      return { timeMs: (idx + 1) * 1000, base64: b64 };
    });

    const selectedDefault = selectDistinctSharpKeyframes(frames);
    expect(selectedDefault.length).toBeLessThanOrEqual(16);
    expect(selectedDefault[0].frameIndex).toBe(0);
    expect(selectedDefault[selectedDefault.length - 1].frameIndex).toBe(23);
    // Strictly chronological
    for (let i = 1; i < selectedDefault.length; i++) {
      expect(selectedDefault[i].frameIndex).toBeGreaterThan(selectedDefault[i - 1].frameIndex);
    }

    const capped8 = selectDistinctSharpKeyframes(frames, { maxKeyframes: 8 });
    expect(capped8).toHaveLength(8);
    expect(capped8[0].frameIndex).toBe(0);
    expect(capped8[capped8.length - 1].frameIndex).toBe(23);
  });

  it('decodes real JPEGs without global Node Buffer (Hermes iOS/Android compatibility)', () => {
    const sample = makeSharpGarmentJpeg([190, 40, 45], [220, 60, 65]);
    const originalBuffer = (globalThis as any).Buffer;
    (globalThis as any).Buffer = undefined;
    try {
      const metrics = analyzeFrameQuality(sample);
      expect(metrics.decodedFromJpeg).toBe(true);
      expect(metrics.sharpness).toBeGreaterThan(0);
      expect(metrics.dHash).toMatch(/^[0-9a-f]{16}$/);
      expect(colorHexDistance(metrics.dominantColorHex, '#BE282D')).toBeLessThan(80);
    } finally {
      (globalThis as any).Buffer = originalBuffer;
    }
  });
});
