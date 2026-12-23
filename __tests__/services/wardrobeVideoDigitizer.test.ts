jest.mock('expo-video', () => ({ createVideoPlayer: jest.fn() }));
jest.mock('expo-file-system/legacy', () => ({ deleteAsync: jest.fn().mockResolvedValue(undefined) }));
jest.mock('expo-image-manipulator', () => ({ ImageManipulator: { manipulate: jest.fn() }, SaveFormat: { JPEG: 'jpeg' } }));

import { ExternalAIService } from '../../src/services/externalAIService';
import { readWardrobeVideoFrames } from '../../src/services/videoFrameSampling';
import {
  deduplicateDetectedWardrobeItems,
  digitizeWardrobeFromVideo,
  type FrameDetectionsInput,
} from '../../src/services/wardrobeVideoDigitizer';

const jpegJs = require('jpeg-js') as {
  encode: (img: { width: number; height: number; data: Uint8Array }, quality: number) => { data: Uint8Array };
};

jest.mock('../../src/services/videoFrameSampling', () => ({
  ...jest.requireActual('../../src/services/videoFrameSampling'),
  readWardrobeVideoFrames: jest.fn(),
}));

jest.mock('../../src/services/externalAIService', () => ({
  ...jest.requireActual('../../src/services/externalAIService'),
  ExternalAIService: {
    digitizeWardrobeFrames: jest.fn(),
    processVideoFrames: jest.fn(),
    classifyOnly: jest.fn(),
  },
}));

function makeSolidOrPatternCropDataUrl(
  baseRgb: [number, number, number],
  stripeRgb?: [number, number, number],
  blur = false
): string {
  const width = 48;
  const height = 48;
  const data = new Uint8Array(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let rgb = baseRgb;
      if (stripeRgb) {
        if (blur) {
          const blend = 0.5 + 0.2 * Math.sin(x / 6);
          rgb = [
            Math.round(baseRgb[0] * blend + stripeRgb[0] * (1 - blend)),
            Math.round(baseRgb[1] * blend + stripeRgb[1] * (1 - blend)),
            Math.round(baseRgb[2] * blend + stripeRgb[2] * (1 - blend)),
          ];
        } else {
          rgb = Math.floor(x / 5) % 2 === 0 ? baseRgb : stripeRgb;
        }
      }
      const idx = (y * width + x) * 4;
      data[idx] = rgb[0];
      data[idx + 1] = rgb[1];
      data[idx + 2] = rgb[2];
      data[idx + 3] = 255;
    }
  }
  const encoded = jpegJs.encode({ width, height, data }, 90);
  return `data:image/jpeg;base64,${Buffer.from(encoded.data).toString('base64')}`;
}

describe('deduplicateDetectedWardrobeItems', () => {
  it('merges cross-frame pan sightings and closet revisit sightings while tracking temporal metadata', () => {
    const whiteShirtSharp = makeSolidOrPatternCropDataUrl([245, 245, 245], [225, 225, 225], false);
    const whiteShirtClipped = makeSolidOrPatternCropDataUrl([245, 245, 245], [235, 235, 235], true);
    const navyBlazerCrop = makeSolidOrPatternCropDataUrl([24, 42, 82], [35, 58, 108], false);
    const khakiChinosCrop = makeSolidOrPatternCropDataUrl([195, 170, 130], [180, 155, 118], false);

    // Camera pans right (items shift left by dx = -0.32 per keyframe), then pans back to revisit white shirt at frame 4
    const detections: FrameDetectionsInput[] = [
      {
        frameIndex: 0,
        timestampMs: 1000,
        items: [
          {
            category: 'shirt',
            section: 'tops',
            specificType: 'oxford shirt',
            color: 'white',
            colorHex: '#F5F5F5',
            pattern: 'solid',
            material: 'cotton',
            style: 'formal',
            description: 'White oxford button-down shirt',
            confidence: 0.78,
            bbox: [0.68, 0.15, 0.25, 0.55],
            cropDataUrl: whiteShirtClipped,
          },
          {
            category: 'blazer',
            section: 'outerwear',
            specificType: 'navy blazer',
            color: 'navy',
            colorHex: '#1B2A4A',
            pattern: 'solid',
            material: 'wool',
            style: 'formal',
            description: 'Navy tailored wool blazer',
            confidence: 0.9,
            bbox: [0.35, 0.12, 0.26, 0.56],
            cropDataUrl: navyBlazerCrop,
          },
        ],
      },
      {
        frameIndex: 1,
        timestampMs: 2500,
        items: [
          {
            category: 'shirt',
            section: 'tops',
            specificType: 'white oxford shirt',
            color: 'white',
            colorHex: '#F7F7F7',
            pattern: 'solid',
            material: 'cotton',
            style: 'formal',
            description: 'Crisp white oxford shirt',
            confidence: 0.95,
            bbox: [0.35, 0.15, 0.25, 0.55], // Unclipped & sharp!
            cropDataUrl: whiteShirtSharp,
          },
          {
            category: 'blazer',
            section: 'outerwear',
            specificType: 'navy blazer',
            color: 'navy',
            colorHex: '#1B2A4A',
            pattern: 'solid',
            material: 'wool',
            style: 'formal',
            description: 'Navy tailored wool blazer',
            confidence: 0.91,
            bbox: [0.03, 0.12, 0.26, 0.56],
            cropDataUrl: navyBlazerCrop,
          },
        ],
      },
      {
        frameIndex: 2,
        timestampMs: 4000,
        items: [
          {
            category: 'pants',
            section: 'bottoms',
            specificType: 'chino trousers',
            color: 'beige',
            colorHex: '#C6AA82',
            pattern: 'solid',
            material: 'cotton',
            style: 'casual',
            description: 'Beige cotton chino trousers',
            confidence: 0.89,
            bbox: [0.42, 0.18, 0.24, 0.62],
            cropDataUrl: khakiChinosCrop,
          },
        ],
      },
      {
        // Revisit pan back to the white oxford shirt seen in frames 0-1
        frameIndex: 4,
        timestampMs: 7500,
        items: [
          {
            category: 'shirt',
            section: 'tops',
            specificType: 'oxford shirt',
            color: 'white',
            colorHex: '#F6F6F6',
            pattern: 'solid',
            material: 'cotton',
            style: 'formal',
            description: 'White oxford shirt',
            confidence: 0.84,
            bbox: [0.74, 0.15, 0.25, 0.55], // Edge-clipped on right
            cropDataUrl: whiteShirtClipped,
          },
        ],
      },
    ];

    const res = deduplicateDetectedWardrobeItems(detections);

    expect(res.rawDetections).toBe(6);
    expect(res.duplicatesMerged).toBe(3);
    expect(res.items).toHaveLength(3);

    const shirt = res.items.find(i => i.category === 'shirt')!;
    const blazer = res.items.find(i => i.category === 'blazer')!;
    const chinos = res.items.find(i => i.category === 'pants')!;

    expect(shirt).toBeDefined();
    expect(shirt.framesDetected).toBe(3);
    expect(shirt.firstSeenMs).toBe(1000);
    expect(shirt.lastSeenMs).toBe(7500);
    // Selected the unclipped sharp crop rather than edge-clipped frames 0 or 4
    expect(shirt.cropDataUrl).toBe(whiteShirtSharp);
    expect(shirt.frameImage).toBe(whiteShirtSharp);
    expect(shirt.frameImage.startsWith('data:image/')).toBe(true);
    expect(shirt.material).toBe('cotton');

    expect(blazer.framesDetected).toBe(2);
    expect(blazer.firstSeenMs).toBe(1000);
    expect(blazer.lastSeenMs).toBe(2500);

    expect(chinos.framesDetected).toBe(1);
    expect(chinos.firstSeenMs).toBe(4000);
    expect(chinos.lastSeenMs).toBe(4000);
  });

  it('NEVER falsely merges distinct garments (white shirt vs blue striped shirt, navy blazer vs navy pants, or side-by-side shirts)', () => {
    const whiteShirtCrop = makeSolidOrPatternCropDataUrl([245, 245, 245]);
    const blueStripedCrop = makeSolidOrPatternCropDataUrl([45, 95, 190], [240, 240, 245]);
    const navyBlazerCrop = makeSolidOrPatternCropDataUrl([22, 36, 74]);
    const navyPantsCrop = makeSolidOrPatternCropDataUrl([22, 36, 74]);
    const secondWhiteShirtCrop = makeSolidOrPatternCropDataUrl([240, 240, 242], [210, 210, 215]);

    const detections: FrameDetectionsInput[] = [
      {
        frameIndex: 0,
        timestampMs: 1000,
        items: [
          {
            category: 'shirt',
            section: 'tops',
            specificType: 'dress shirt',
            color: 'white',
            colorHex: '#F5F5F5',
            pattern: 'solid',
            bbox: [0.1, 0.15, 0.22, 0.52],
            cropDataUrl: whiteShirtCrop,
          },
          {
            category: 'shirt',
            section: 'tops',
            specificType: 'dress shirt',
            color: 'white',
            colorHex: '#F3F3F5',
            pattern: 'solid',
            bbox: [0.45, 0.15, 0.22, 0.52], // Second white shirt visible in SAME frame
            cropDataUrl: secondWhiteShirtCrop,
          },
        ],
      },
      {
        frameIndex: 1,
        timestampMs: 2000,
        items: [
          {
            category: 'shirt',
            section: 'tops',
            specificType: 'striped shirt',
            color: 'blue',
            colorHex: '#2D5FBE',
            pattern: 'striped',
            bbox: [0.1, 0.15, 0.22, 0.52], // Same location after pan, totally different shirt
            cropDataUrl: blueStripedCrop,
          },
          {
            category: 'blazer',
            section: 'outerwear',
            specificType: 'blazer',
            color: 'navy',
            colorHex: '#16244A',
            pattern: 'solid',
            bbox: [0.45, 0.12, 0.24, 0.55],
            cropDataUrl: navyBlazerCrop,
          },
          {
            category: 'pants',
            section: 'bottoms',
            specificType: 'dress pants',
            color: 'navy',
            colorHex: '#16244A',
            pattern: 'solid',
            bbox: [0.72, 0.18, 0.2, 0.6], // Same color navy, different section
            cropDataUrl: navyPantsCrop,
          },
        ],
      },
    ];

    const res = deduplicateDetectedWardrobeItems(detections);

    expect(res.items).toHaveLength(5);
    expect(res.duplicatesMerged).toBe(0);
    expect(res.items.filter(i => i.category === 'shirt')).toHaveLength(3);
    expect(res.items.filter(i => i.section === 'outerwear')).toHaveLength(1);
    expect(res.items.filter(i => i.section === 'bottoms')).toHaveLength(1);
  });

  it('majority votes attributes across sightings and guarantees frameImage starts with data:image/', () => {
    const detections: FrameDetectionsInput[] = [
      {
        frameIndex: 0,
        timestampMs: 1000,
        items: [
          {
            category: 'sweater',
            section: 'tops',
            specificType: 'crewneck sweater',
            color: 'red',
            colorHex: '#C82829',
            pattern: 'solid',
            material: 'wool',
            style: 'casual',
            confidence: 0.92,
            bbox: [0.25, 0.2, 0.35, 0.5],
            cropDataUrl: 'rawBase64WithoutPrefix',
          },
        ],
      },
      {
        frameIndex: 1,
        timestampMs: 2000,
        items: [
          {
            category: 'sweater',
            section: 'tops',
            specificType: 'crewneck sweater',
            color: 'red',
            colorHex: '#C42426',
            pattern: 'solid',
            material: 'wool',
            style: 'casual',
            confidence: 0.88,
            bbox: [0.26, 0.2, 0.35, 0.5],
            cropDataUrl: 'data:image/jpeg;base64,sighting-2',
          },
        ],
      },
      {
        frameIndex: 2,
        timestampMs: 3000,
        items: [
          {
            category: 'sweater',
            section: 'tops',
            specificType: 'crewneck sweater',
            color: 'orange', // outlier frame
            colorHex: '#E07020',
            pattern: 'solid',
            material: 'cotton',
            style: 'sport',
            confidence: 0.4,
            bbox: [0.0, 0.2, 0.2, 0.5], // edge-clipped outlier
            cropDataUrl: 'data:image/jpeg;base64,sighting-3-clipped',
          },
        ],
      },
    ];

    const res = deduplicateDetectedWardrobeItems(detections);
    expect(res.items).toHaveLength(1);
    const sweater = res.items[0];
    expect(sweater.color).toBe('red');
    expect(sweater.material).toBe('wool');
    expect(sweater.style).toBe('casual');
    expect(sweater.frameImage.startsWith('data:image/')).toBe(true);
    expect(sweater.framesDetected).toBe(3);
  });

  it('merges cross-frame VLM label jitter (polo/shirt, lavender purple/pink, blazer/jacket, multicolor checkered, minor stripe trim) without merging distinct items', () => {
    const whitePoloCrop = makeSolidOrPatternCropDataUrl([242, 242, 244]);
    const lavenderCrop = makeSolidOrPatternCropDataUrl([230, 215, 245]);
    const brownBlazerCrop = makeSolidOrPatternCropDataUrl([135, 88, 45]);
    const checkeredShirtCrop = makeSolidOrPatternCropDataUrl([160, 82, 45], [240, 240, 240]);
    const purpleSweaterCrop = makeSolidOrPatternCropDataUrl([88, 52, 165], [240, 240, 240], true);
    const blackCoatCrop = makeSolidOrPatternCropDataUrl([18, 18, 22]);

    const detections: FrameDetectionsInput[] = [
      {
        frameIndex: 0,
        timestampMs: 1000,
        items: [
          {
            category: 'shirt',
            section: 'tops',
            specificType: 'white long-sleeve polo shirt',
            color: 'white',
            colorHex: '#FFFFFF',
            pattern: 'solid',
            bbox: [0.08, 0.14, 0.2, 0.5],
            cropDataUrl: whitePoloCrop,
          },
          {
            category: 'shirt',
            section: 'tops',
            specificType: 'light purple button-down shirt',
            color: 'purple',
            colorHex: '#E6D7F5',
            pattern: 'solid',
            bbox: [0.32, 0.14, 0.2, 0.5],
            cropDataUrl: lavenderCrop,
          },
          {
            category: 'blazer',
            section: 'outerwear',
            specificType: 'brown suede blazer',
            color: 'brown',
            colorHex: '#8B5A2B',
            pattern: 'solid',
            bbox: [0.56, 0.14, 0.22, 0.55],
            cropDataUrl: brownBlazerCrop,
          },
          {
            category: 'shirt',
            section: 'tops',
            specificType: 'checkered button-up shirt',
            color: 'multicolor',
            colorHex: '#A0522D',
            pattern: 'checkered',
            bbox: [0.79, 0.14, 0.18, 0.5],
            cropDataUrl: checkeredShirtCrop,
          },
        ],
      },
      {
        frameIndex: 1,
        timestampMs: 2200,
        items: [
          {
            category: 'shirt',
            section: 'tops',
            specificType: 'white long-sleeve button-down shirt',
            color: 'white',
            colorHex: '#FFFFFF',
            pattern: 'solid',
            bbox: [0.09, 0.14, 0.2, 0.5],
            cropDataUrl: whitePoloCrop,
          },
          {
            category: 'shirt',
            section: 'tops',
            specificType: 'long-sleeve button-down shirt',
            color: 'pink',
            colorHex: '#E8D8F8',
            pattern: 'solid',
            bbox: [0.33, 0.14, 0.2, 0.5],
            cropDataUrl: lavenderCrop,
          },
          {
            category: 'jacket',
            section: 'outerwear',
            specificType: 'brown suede jacket',
            color: 'brown',
            colorHex: '#8B4513',
            pattern: 'solid',
            bbox: [0.57, 0.14, 0.22, 0.55],
            cropDataUrl: brownBlazerCrop,
          },
          {
            category: 'shirt',
            section: 'tops',
            specificType: 'checkered button-up shirt',
            color: 'brown',
            colorHex: '#A0522D',
            pattern: 'checkered',
            bbox: [0.78, 0.14, 0.18, 0.5],
            cropDataUrl: checkeredShirtCrop,
          },
        ],
      },
      {
        frameIndex: 2,
        timestampMs: 3600,
        items: [
          {
            category: 'sweater',
            section: 'tops',
            specificType: 'purple crewneck sweater',
            color: 'purple',
            colorHex: '#502060',
            pattern: 'solid',
            bbox: [0.18, 0.15, 0.24, 0.52],
            cropDataUrl: purpleSweaterCrop,
          },
          {
            category: 'coat',
            section: 'outerwear',
            specificType: 'black overcoat',
            color: 'black',
            colorHex: '#121216',
            pattern: 'solid',
            bbox: [0.55, 0.15, 0.24, 0.6],
            cropDataUrl: blackCoatCrop,
          },
        ],
      },
      {
        frameIndex: 3,
        timestampMs: 4800,
        items: [
          {
            category: 'sweater',
            section: 'tops',
            specificType: 'purple sweater with white stripes',
            color: 'purple',
            colorHex: '#5E35B1',
            pattern: 'striped',
            bbox: [0.19, 0.15, 0.24, 0.52],
            cropDataUrl: purpleSweaterCrop,
          },
        ],
      },
    ];

    const res = deduplicateDetectedWardrobeItems(detections);
    // 4 jitter items + 1 purple sweater + 1 distinct black overcoat = 6 unique items
    expect(res.items).toHaveLength(6);
    expect(res.duplicatesMerged).toBe(5);
    expect(res.items.some(i => i.color === 'black' && i.section === 'outerwear')).toBe(true);
    expect(res.items.some(i => i.color === 'brown' && i.section === 'outerwear')).toBe(true);
  });
});

describe('digitizeWardrobeFromVideo orchestration', () => {
  const originalEnvUrl = process.env.EXPO_PUBLIC_ALICEVISION_URL;
  const originalFetch = global.fetch;

  beforeEach(() => {
    jest.clearAllMocks();
    delete process.env.EXPO_PUBLIC_ALICEVISION_URL;
  });

  afterEach(() => {
    if (originalEnvUrl === undefined) delete process.env.EXPO_PUBLIC_ALICEVISION_URL;
    else process.env.EXPO_PUBLIC_ALICEVISION_URL = originalEnvUrl;
    global.fetch = originalFetch;
    jest.useRealTimers();
  });

  it('uses AliceVision /digitize-frames when EXPO_PUBLIC_ALICEVISION_URL passes 2.5s /health check', async () => {
    process.env.EXPO_PUBLIC_ALICEVISION_URL = 'http://alicevision.local:5050/';

    const frameA = makeSolidOrPatternCropDataUrl([240, 240, 240]);
    const frameB = makeSolidOrPatternCropDataUrl([30, 50, 100]);
    (readWardrobeVideoFrames as jest.Mock).mockResolvedValueOnce([
      { timeMs: 1000, base64: frameA },
      { timeMs: 2000, base64: frameB },
    ]);

    global.fetch = jest.fn(async (url: RequestInfo | URL) => {
      const urlStr = String(url);
      if (urlStr === 'http://alicevision.local:5050/health') {
        return { ok: true, json: async () => ({ status: 'ok' }) } as Response;
      }
      if (urlStr === 'http://alicevision.local:5050/digitize-frames') {
        return {
          ok: true,
          json: async () => ({
            success: true,
            items: [
              {
                track_id: 1,
                category: 'shirt',
                section: 'tops',
                specific_type: 'linen shirt',
                color: 'white',
                color_hex: '#F8F8F8',
                pattern: 'solid',
                material: 'linen',
                style: 'casual',
                description: 'White linen shirt',
                confidence: 0.94,
                bbox: [0.2, 0.15, 0.3, 0.55],
                crop_base64: 'data:image/jpeg;base64,alice-crop-1',
                cutout_base64: 'alice-cutout-png',
                frames_detected: 2,
                first_seen_ms: 1000,
                last_seen_ms: 2000,
              },
            ],
            stats: {
              frames_sampled: 2,
              keyframes_analyzed: 2,
              raw_detections: 2,
              duplicates_merged: 1,
            },
          }),
        } as Response;
      }
      throw new Error(`Unexpected URL ${urlStr}`);
    });

    const stages: string[] = [];
    const result = await digitizeWardrobeFromVideo('file:///closet.mp4', {
      onProgress: p => stages.push(p.stage),
    });

    expect(result.stats.source).toBe('alicevision');
    expect(result.stats.duplicatesMerged).toBe(1);
    expect(result.items).toHaveLength(1);
    expect(result.items[0]).toMatchObject({
      trackId: 1,
      category: 'shirt',
      specificType: 'linen shirt',
      colorHex: '#F8F8F8',
      frameImage: 'data:image/jpeg;base64,alice-crop-1',
      cutoutImage: 'data:image/png;base64,alice-cutout-png',
      framesDetected: 2,
    });
    expect(ExternalAIService.digitizeWardrobeFrames).not.toHaveBeenCalled();
    expect(stages).toEqual(['sampling', 'filtering', 'filtering', 'analyzing', 'complete']);
  });

  it('falls back seamlessly to Edge AI pipeline when AliceVision /health stalls past 2.5s or fails', async () => {
    jest.useFakeTimers();
    process.env.EXPO_PUBLIC_ALICEVISION_URL = 'http://stalled-alice:5050';

    // Transport ignores abort signal — verifies 2.5s Promise.race deadline
    global.fetch = jest.fn(() => new Promise<Response>(() => {}));

    const crop1 = makeSolidOrPatternCropDataUrl([240, 240, 240], [210, 210, 210]);
    const crop2 = makeSolidOrPatternCropDataUrl([35, 70, 140], [20, 45, 95]);
    (readWardrobeVideoFrames as jest.Mock).mockResolvedValueOnce([
      { timeMs: 1000, base64: crop1 },
      { timeMs: 2000, base64: crop1 }, // duplicate frame filtered before AI call
      { timeMs: 3000, base64: crop2 },
    ]);

    (ExternalAIService.digitizeWardrobeFrames as jest.Mock).mockResolvedValueOnce({
      success: true,
      frames: [
        {
          frameIndex: 0,
          timestampMs: 1000,
          items: [
            {
              category: 'shirt',
              section: 'tops',
              specificType: 'white dress shirt',
              color: 'white',
              colorHex: '#F5F5F5',
              pattern: 'solid',
              material: 'cotton',
              style: 'formal',
              description: 'White dress shirt',
              confidence: 0.93,
              bbox: [0.2, 0.15, 0.3, 0.5],
              cropDataUrl: crop1,
            },
          ],
        },
        {
          frameIndex: 1,
          timestampMs: 3000,
          items: [
            {
              category: 'jeans',
              section: 'bottoms',
              specificType: 'denim jeans',
              color: 'blue',
              colorHex: '#254C8F',
              pattern: 'solid',
              material: 'denim',
              style: 'casual',
              description: 'Blue denim jeans',
              confidence: 0.9,
              bbox: [0.3, 0.2, 0.3, 0.6],
              cropDataUrl: crop2,
            },
          ],
        },
      ],
    });

    const pending = digitizeWardrobeFromVideo('file:///closet.mp4');
    await Promise.resolve();
    await jest.advanceTimersByTimeAsync(2500);
    const result = await pending;

    expect(jest.getTimerCount()).toBe(0);
    expect(result.stats.source).toBe('edge-ai');
    expect(result.stats.framesSampled).toBe(3);
    expect(result.stats.keyframesAnalyzed).toBe(2);
    expect(result.items).toHaveLength(2);
    expect(ExternalAIService.digitizeWardrobeFrames).toHaveBeenCalledTimes(1);
    expect(ExternalAIService.digitizeWardrobeFrames).toHaveBeenCalledWith(
      [crop1, crop2],
      [1000, 3000],
      undefined
    );
  });

  it('cancels cleanly on AbortSignal or isCurrent() === false without calling Edge AI', async () => {
    const controller = new AbortController();
    let current = true;

    (readWardrobeVideoFrames as jest.Mock).mockImplementationOnce(async () => {
      current = false;
      return [{ timeMs: 1000, base64: 'mock-frame' }];
    });

    await expect(
      digitizeWardrobeFromVideo('file:///closet.mp4', {
        signal: controller.signal,
        isCurrent: () => current,
      })
    ).rejects.toMatchObject({ name: 'AbortError' });

    expect(ExternalAIService.digitizeWardrobeFrames).not.toHaveBeenCalled();

    controller.abort();
    await expect(
      digitizeWardrobeFromVideo('file:///closet.mp4', { signal: controller.signal })
    ).rejects.toMatchObject({ name: 'AbortError' });
    expect(readWardrobeVideoFrames).toHaveBeenCalledTimes(1);
  });

  it('applies native ImageManipulator bbox crop fallback when Edge returns an uncropped full frame', async () => {
    const { ImageManipulator } = require('expo-image-manipulator') as {
      ImageManipulator: { manipulate: jest.Mock };
    };
    const fullFrame = makeSolidOrPatternCropDataUrl([20, 45, 95], [35, 65, 125], false);
    const rawB64 = fullFrame.split(',')[1];
    (readWardrobeVideoFrames as jest.Mock).mockResolvedValueOnce([{ timeMs: 1000, base64: rawB64 }]);
    (ExternalAIService.digitizeWardrobeFrames as jest.Mock).mockResolvedValueOnce({
      success: true,
      frames: [
        {
          frameIndex: 0,
          timestampMs: 1000,
          items: [
            {
              category: 'blazer',
              section: 'outerwear',
              specificType: 'navy blazer',
              color: 'navy',
              colorHex: '#1B2A4A',
              pattern: 'solid',
              material: 'wool',
              style: 'formal',
              description: 'Navy wool blazer',
              confidence: 0.94,
              bbox: [0.1, 0.1, 0.4, 0.6],
              cropDataUrl: fullFrame, // Identical to full frame => Edge skipped crop
            },
          ],
        },
      ],
    });

    const crop = jest.fn();
    const resize = jest.fn();
    const release = jest.fn();
    const firstRender = { width: 1000, height: 800, release: jest.fn(), saveAsync: jest.fn() };
    const secondRender = {
      width: 448,
      height: 576,
      release: jest.fn(),
      saveAsync: jest.fn().mockResolvedValue({ uri: 'file:///local-crop.jpg', base64: 'LOCAL_CROPPED_B64' }),
    };
    const context = {
      crop,
      resize,
      release,
      renderAsync: jest.fn().mockResolvedValueOnce(firstRender).mockResolvedValueOnce(secondRender),
    };
    ImageManipulator.manipulate.mockReturnValueOnce(context);

    const result = await digitizeWardrobeFromVideo('file:///closet.mp4', { maxKeyframes: 4 });
    expect(ImageManipulator.manipulate).toHaveBeenCalledWith(fullFrame);
    expect(crop).toHaveBeenCalledTimes(1);
    expect(result.items).toHaveLength(1);
    expect(result.items[0].cropDataUrl).toBe('data:image/jpeg;base64,LOCAL_CROPPED_B64');
    expect(result.items[0].frameImage).toBe('data:image/jpeg;base64,LOCAL_CROPPED_B64');
    expect(release).toHaveBeenCalledTimes(1);
  });
});
