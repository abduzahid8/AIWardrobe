import axios from 'axios';
import * as ImageManipulator from 'expo-image-manipulator';
import { supabase } from '../../lib/supabase';
import useBodyProfileStore from '../../store/bodyProfileStore';
import {
  buildOfflineFallbackMannequinSpec,
  deriveMannequinFromPhoto,
  MannequinServiceError,
  renderMultiGarmentOutfit,
} from '../../src/services/mannequinService';
import { virtualTryOn } from '../../src/services/ai/scanService';
import { computeCanvasGarmentLayers } from '../../src/components/MannequinCanvas';
import type { MannequinSpec } from '../../src/types/mannequin';

jest.mock('axios');
jest.mock('../../src/config/env', () => ({
  __esModule: true,
  Config: {
    supabase: { url: 'https://test.supabase.co', anonKey: 'test-key' },
    api: { url: 'http://localhost:3000', alicevisionUrl: 'http://localhost:5050' },
  },
  default: {
    supabase: { url: 'https://test.supabase.co', anonKey: 'test-key' },
    api: { url: 'http://localhost:3000', alicevisionUrl: 'http://localhost:5050' },
  },
}));
jest.mock('expo-image-manipulator', () => ({
  manipulateAsync: jest.fn(),
  SaveFormat: { JPEG: 'jpeg', PNG: 'png', WEBP: 'webp' },
}));

const mockedAxios = axios as jest.Mocked<typeof axios>;
const mockedManipulateAsync = ImageManipulator.manipulateAsync as jest.Mock;

function makeAxiosStatusError(status: number, data: Record<string, unknown>) {
  return Object.assign(new Error(`HTTP ${status}`), {
    isAxiosError: true,
    response: { status, data },
  });
}

describe('Client Mannequin Service, Canvas & Legacy Try-On Boundaries', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    useBodyProfileStore.getState().reset();
    (supabase.auth.getSession as jest.Mock).mockResolvedValue({
      data: { session: { access_token: 'jwt-boundary-token', user: { id: 'u-b' } } },
      error: null,
    });
    mockedManipulateAsync.mockResolvedValue({
      uri: 'file:///tmp/norm.jpg',
      width: 768,
      height: 1024,
      base64: 'bm9ybQ==',
    });
  });

  it('clamps extreme/NaN offline fallback inputs and marks low confidence + explicit unknowns', () => {
    const specExtreme = buildOfflineFallbackMannequinSpec({
      heightCm: 999,
      weightKg: -20,
      bodyType: 'average',
      gender: 'prefer_not_to_say',
    });
    expect(specExtreme.derivationMethod).toBe('fallback_default');
    expect(specExtreme.confidence.overall).toBe('low');
    expect(specExtreme.confidence.score).toBeLessThanOrEqual(0.35);
    expect(specExtreme.unknowns).toContain('offline_client_fallback_no_pixel_cv');
    expect(specExtreme.estimatedMeasurementsCm.heightCm).toBe(250);

    const specNaN = buildOfflineFallbackMannequinSpec({
      heightCm: Number.NaN,
      weightKg: Number.NaN,
    });
    for (const v of Object.values(specNaN.proportions)) {
      expect(Number.isFinite(v)).toBe(true);
    }
    for (const pt of Object.values(specNaN.landmarks)) {
      expect(Number.isFinite(pt.x) && Number.isFinite(pt.y)).toBe(true);
    }
    for (const v of Object.values(specNaN.estimatedMeasurementsCm)) {
      expect(Number.isFinite(v) && v > 0).toBe(true);
    }
  });

  it('never falls back to offline or edge proxy on 401/403/422 in deriveMannequinFromPhoto and renderMultiGarmentOutfit', async () => {
    mockedAxios.isAxiosError = jest.fn().mockReturnValue(true) as never;

    for (const status of [401, 403, 422]) {
      mockedAxios.post = jest.fn().mockRejectedValueOnce(
        makeAxiosStatusError(status, { error: `Denied ${status}`, code: status === 403 ? 'UPGRADE_REQUIRED' : 'ERR' })
      );

      await expect(
        deriveMannequinFromPhoto(
          { photoUri: 'file:///DCIM/p.jpg' },
          { allowOfflineFallback: true, fallbackToEdgeProxy: true },
        ),
      ).rejects.toMatchObject({ status });
      expect(mockedAxios.post).toHaveBeenCalledTimes(1);
    }

    const spec: MannequinSpec = buildOfflineFallbackMannequinSpec();
    for (const status of [401, 403, 422]) {
      mockedAxios.post = jest.fn().mockRejectedValueOnce(
        makeAxiosStatusError(status, { error: `Render denied ${status}`, code: 'UPGRADE_REQUIRED' })
      );
      await expect(
        renderMultiGarmentOutfit(
          {
            mannequinSpec: spec,
            garments: [{ id: 'g1', slot: 'top', imageUri: 'https://cdn.example.com/t.png' }],
          },
          { fallbackToEdgeProxy: true },
        ),
      ).rejects.toMatchObject({ status });
      expect(mockedAxios.post).toHaveBeenCalledTimes(1);
    }
  });

  it('computeCanvasGarmentLayers handles 6-item outfit, dress+top/bottom replacement, and NaN landmarks safely', () => {
    const base = buildOfflineFallbackMannequinSpec();
    const withNaN: MannequinSpec = {
      ...base,
      landmarks: {
        ...base.landmarks,
        neckBase: { x: Number.NaN, y: Number.NaN },
      },
      proportions: {
        ...base.proportions,
        shoulderTiltDeg: Number.NaN,
      },
    };

    const layers6 = computeCanvasGarmentLayers(
      [
        { id: 'h', name: 'Hat', slot: 'accessory', imageUri: 'https://a/h.png' },
        { id: 'b', name: 'Bag', slot: 'accessory', imageUri: 'https://a/b.png' },
        { id: 'l', name: 'Jacket', slot: 'layer', imageUri: 'https://a/l.png' },
        { id: 't', name: 'Tee', slot: 'top', tuckPolicy: 'tucked', imageUri: 'https://a/t.png' },
        { id: 'p', name: 'Pants', slot: 'bottom', imageUri: 'https://a/p.png' },
        { id: 's', name: 'Shoes', slot: 'shoes', imageUri: 'https://a/s.png' },
      ],
      withNaN,
      270,
      360,
    );

    expect(layers6).toHaveLength(6);
    expect(layers6.map((l) => l.garment.slot)).toEqual(['shoes', 'top', 'bottom', 'layer', 'accessory', 'accessory']);
    for (const l of layers6) {
      expect(Number.isFinite(l.left) && Number.isFinite(l.top)).toBe(true);
      expect(Number.isFinite(l.width) && l.width > 0).toBe(true);
      expect(Number.isFinite(l.height) && l.height > 0).toBe(true);
      expect(l.left).toBeGreaterThanOrEqual(0);
      expect(l.top).toBeGreaterThanOrEqual(0);
      expect(l.left + l.width).toBeLessThanOrEqual(270);
      expect(l.top + l.height).toBeLessThanOrEqual(360);
    }

    const dressLayers = computeCanvasGarmentLayers(
      [
        { id: 't', slot: 'top', imageUri: 'https://a/t.png' },
        { id: 'p', slot: 'bottom', imageUri: 'https://a/p.png' },
        { id: 'd', slot: 'dress', imageUri: 'https://a/d.png' },
        { id: 'l', slot: 'layer', imageUri: 'https://a/l.png' },
      ],
      base,
      270,
      360,
    );
    expect(dressLayers.map((l) => l.garment.slot)).toEqual(['dress', 'layer']);
  });

  it('REGRESSION: computeCanvasGarmentLayers clamps upper-garment width inside canvas when shoulderSpan is wide', () => {
    const base = buildOfflineFallbackMannequinSpec();
    const wideShoulders: MannequinSpec = {
      ...base,
      landmarks: {
        ...base.landmarks,
        leftShoulder: { x: 0.02, y: 0.23 },
        rightShoulder: { x: 0.98, y: 0.23 },
      },
    };
    const layers = computeCanvasGarmentLayers(
      [{ id: 't', slot: 'top', imageUri: 'https://a/t.png' }],
      wideShoulders,
      270,
      360,
    );
    expect(layers[0].left).toBeGreaterThanOrEqual(0);
    expect(layers[0].left + layers[0].width).toBeLessThanOrEqual(270);
  });

  it('REGRESSION: scanService.virtualTryOn does not burn 3x retry backoff on non-retryable 401/403/422 rejections', async () => {
    mockedAxios.isAxiosError = jest.fn().mockReturnValue(true) as never;
    const timeoutSpy = jest.spyOn(global, 'setTimeout').mockImplementation(((cb: () => void) => {
      cb();
      return 0 as unknown as NodeJS.Timeout;
    }) as typeof setTimeout);

    try {
      mockedAxios.post = jest.fn().mockRejectedValue(
        makeAxiosStatusError(403, { error: 'Upgrade required', code: 'UPGRADE_REQUIRED' })
      );

      await expect(
        virtualTryOn('data:image/jpeg;base64,human', 'data:image/png;base64,garment'),
      ).rejects.toThrow();

      // Should fail immediately on 403 rather than retrying 4 total attempts
      expect(mockedAxios.post).toHaveBeenCalledTimes(1);
    } finally {
      timeoutSpy.mockRestore();
    }
  });
});
