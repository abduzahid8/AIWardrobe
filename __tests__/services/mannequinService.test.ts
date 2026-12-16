import axios from 'axios';
import * as ImageManipulator from 'expo-image-manipulator';
import { supabase } from '../../lib/supabase';
import useBodyProfileStore, {
  selectActiveMannequinSpec,
  selectActiveProfile,
} from '../../store/bodyProfileStore';
import {
  buildOfflineFallbackMannequinSpec,
  clearMannequinClientCache,
  clothingItemsToGarmentInputs,
  deriveMannequinFromPhoto,
  MANNEQUIN_JPEG_QUALITY,
  MANNEQUIN_MAX_PHOTO_HEIGHT,
  MANNEQUIN_MAX_PHOTO_WIDTH,
  MannequinServiceError,
  mapCategoryToTryOnSlot,
  normalizeGarmentForTryOn,
  normalizePhotoForMannequin,
  renderMultiGarmentOutfit,
} from '../../src/services/mannequinService';
import { virtualTryOn } from '../../src/services/ai/scanService';
import {
  createTryOnRequest,
  planMultiItemTryOn,
  syntheticFitDisclaimer,
  tryOnUnavailable,
} from '../../src/services/vision/outfitBoard';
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

function makeSpec(overrides: Partial<MannequinSpec> = {}): MannequinSpec {
  const base = buildOfflineFallbackMannequinSpec({
    heightCm: 178,
    weightKg: 74,
    bodyType: 'mesomorph',
    gender: 'male',
  });
  return {
    ...base,
    id: 'mq_server_123',
    sourcePhotoSha256: 'abc123',
    derivationMethod: 'cv_silhouette_v1',
    confidence: {
      overall: 'high',
      score: 0.88,
      perZone: {
        shoulders: 'high',
        torso: 'high',
        waistHips: 'high',
        legs: 'high',
        skinTone: 'medium',
      },
    },
    unknowns: [],
    ...overrides,
  };
}

beforeEach(() => {
  jest.clearAllMocks();
  clearMannequinClientCache();
  useBodyProfileStore.getState().reset();
  (supabase.auth.getSession as jest.Mock).mockResolvedValue({
    data: { session: { access_token: 'jwt-test-token', user: { id: 'user-1' } } },
    error: null,
  });
  mockedManipulateAsync.mockResolvedValue({
    uri: 'file:///tmp/normalized.jpg',
    width: 768,
    height: 1024,
    base64: 'bm9ybWFsaXplZA==',
  });
});

describe('mannequinService', () => {
  describe('normalizePhotoForMannequin', () => {
    it('resizes uploaded photo to max 768x1024 JPEG 0.85 with base64', async () => {
      const res = await normalizePhotoForMannequin('file:///DCIM/photo.jpg');

      expect(mockedManipulateAsync).toHaveBeenCalledWith(
        'file:///DCIM/photo.jpg',
        [{ resize: { width: MANNEQUIN_MAX_PHOTO_WIDTH } }],
        {
          compress: MANNEQUIN_JPEG_QUALITY,
          format: ImageManipulator.SaveFormat.JPEG,
          base64: true,
        },
      );
      expect(res.dataUri).toBe('data:image/jpeg;base64,bm9ybWFsaXplZA==');
      expect(res.width).toBe(768);
      expect(res.height).toBe(1024);
    });

    it('runs a second height-cap pass if resized photo exceeds 1024px tall', async () => {
      mockedManipulateAsync
        .mockResolvedValueOnce({
          uri: 'file:///tmp/step1.jpg',
          width: 768,
          height: 1400,
          base64: 'c3RlcDE=',
        })
        .mockResolvedValueOnce({
          uri: 'file:///tmp/step2.jpg',
          width: 562,
          height: 1024,
          base64: 'c3RlcDI=',
        });

      const res = await normalizePhotoForMannequin('file:///DCIM/tall.jpg');

      expect(mockedManipulateAsync).toHaveBeenCalledTimes(2);
      expect(mockedManipulateAsync).toHaveBeenNthCalledWith(
        2,
        'file:///tmp/step1.jpg',
        [{ resize: { height: MANNEQUIN_MAX_PHOTO_HEIGHT } }],
        expect.objectContaining({
          compress: 0.85,
          base64: true,
        }),
      );
      expect(res.height).toBe(1024);
      expect(res.base64).toBe('c3RlcDI=');
    });

    it('preserves PNG alpha channel in normalizeGarmentForTryOn', async () => {
      mockedManipulateAsync.mockResolvedValueOnce({
        uri: 'file:///tmp/shirt.png',
        width: 720,
        height: 960,
        base64: 'cG5nZGF0YQ==',
      });

      const res = await normalizeGarmentForTryOn('file:///bundle/basic_white_tshirt.png');
      expect(mockedManipulateAsync).toHaveBeenCalledWith(
        'file:///bundle/basic_white_tshirt.png',
        [{ resize: { width: MANNEQUIN_MAX_PHOTO_WIDTH } }],
        expect.objectContaining({
          format: ImageManipulator.SaveFormat.PNG,
          base64: true,
        }),
      );
      expect(res.dataUri).toBe('data:image/png;base64,cG5nZGF0YQ==');
    });
  });

  describe('deriveMannequinFromPhoto', () => {
    it('normalizes photo and calls POST /api/mannequin/derive with Supabase JWT auth header', async () => {
      const serverSpec = makeSpec();
      mockedAxios.post = jest.fn().mockResolvedValueOnce({
        data: {
          success: true,
          mannequinSpec: serverSpec,
          cached: false,
          elapsedMs: 95,
        },
      });

      const res = await deriveMannequinFromPhoto({
        photoUri: 'file:///DCIM/user.jpg',
        heightCm: 178,
        gender: 'male',
      });

      expect(mockedManipulateAsync).toHaveBeenCalled();
      expect(mockedAxios.post).toHaveBeenCalledWith(
        'http://localhost:3000/api/mannequin/derive',
        expect.objectContaining({
          photoBase64: 'data:image/jpeg;base64,bm9ybWFsaXplZA==',
          heightCm: 178,
          gender: 'male',
        }),
        expect.objectContaining({
          headers: expect.objectContaining({
            Authorization: 'Bearer jwt-test-token',
          }),
        }),
      );
      expect(res.mannequinSpec.id).toBe('mq_server_123');
      expect(res.mannequinSpec.derivationMethod).toBe('cv_silhouette_v1');
      expect(res.offlineFallback).toBe(false);

      // Second identical derivation hits in-memory client cache without extra HTTP call
      const cachedRes = await deriveMannequinFromPhoto({
        photoUri: 'file:///DCIM/user.jpg',
        heightCm: 178,
        gender: 'male',
      });
      expect(cachedRes.cached).toBe(true);
      expect(cachedRes.mannequinSpec.id).toBe('mq_server_123');
      expect(mockedAxios.post).toHaveBeenCalledTimes(1);
    });

    it('returns transparent low-confidence offline fallback when backend is unreachable', async () => {
      mockedAxios.post = jest.fn().mockRejectedValueOnce(new Error('Network Error'));

      const res = await deriveMannequinFromPhoto({
        photoUri: 'file:///DCIM/user.jpg',
        heightCm: 172,
        weightKg: 66,
        bodyType: 'hourglass',
        gender: 'female',
      });

      expect(res.success).toBe(true);
      expect(res.offlineFallback).toBe(true);
      expect(res.transport).toBe('offline_fallback');
      expect(res.mannequinSpec.derivationMethod).toBe('fallback_default');
      expect(res.mannequinSpec.confidence.overall).toBe('low');
      expect(res.mannequinSpec.confidence.score).toBeLessThanOrEqual(0.35);
      expect(res.mannequinSpec.unknowns).toEqual(['offline_client_fallback_no_pixel_cv']);
      expect(res.mannequinSpec.bodyType).toBe('hourglass');
      expect(res.mannequinSpec.genderPresentation).toBe('female');
    });

    it('does not swallow explicit 422 invalid-photo validation rejections into offline fallback', async () => {
      const err422 = Object.assign(new Error('Unprocessable Entity'), {
        isAxiosError: true,
        response: { status: 422, data: { error: 'Could not isolate a human figure', code: 'invalid_photo' } },
      });
      mockedAxios.isAxiosError = jest.fn().mockReturnValue(true) as never;
      mockedAxios.post = jest.fn().mockRejectedValueOnce(err422);

      await expect(
        deriveMannequinFromPhoto({ photoUri: 'file:///DCIM/blank.jpg' }),
      ).rejects.toThrow(MannequinServiceError);
    });
  });

  describe('buildOfflineFallbackMannequinSpec', () => {
    it('parameterizes proportions distinctly from BodyProfile build and dimensions', () => {
      const slim = buildOfflineFallbackMannequinSpec({
        heightCm: 180,
        weightKg: 62,
        bodyType: 'ectomorph',
        gender: 'male',
      });
      const broad = buildOfflineFallbackMannequinSpec({
        heightCm: 174,
        weightKg: 98,
        bodyType: 'endomorph',
        gender: 'male',
      });

      expect(slim.derivationMethod).toBe('fallback_default');
      expect(slim.confidence.overall).toBe('low');
      expect(slim.confidence.score).toBeLessThanOrEqual(0.35);
      expect(slim.unknowns).toContain('offline_client_fallback_no_pixel_cv');
      expect(broad.proportions.waistWidthRatio).toBeGreaterThan(slim.proportions.waistWidthRatio);
      expect(broad.estimatedMeasurementsCm.waistCm).toBeGreaterThan(slim.estimatedMeasurementsCm.waistCm);
    });
  });

  describe('renderMultiGarmentOutfit', () => {
    it('calls POST /api/tryon/render with auth headers and returns composite result', async () => {
      const spec = makeSpec();
      const mockResult = {
        success: true as const,
        resultImage: 'data:image/png;base64,iVBORw0KGgo=',
        mannequinId: spec.id,
        width: 768,
        height: 1024,
        zOrder: ['shoes', 'bottom', 'top', 'layer'] as const,
        placements: [],
        diagnostics: {
          cacheHits: { mannequin: false, garments: 0 },
          timingsMs: { mannequinRender: 12, garmentPrep: 24, composite: 18, total: 54 },
          warnings: [],
        },
      };
      mockedAxios.post = jest.fn().mockResolvedValueOnce({ data: mockResult });

      const result = await renderMultiGarmentOutfit({
        mannequinSpec: spec,
        garments: [
          { id: 't1', slot: 'top', imageUri: 'https://cdn.example.com/tee.png' },
          { id: 'b1', slot: 'bottom', imageUri: 'https://cdn.example.com/pants.png' },
        ],
      });

      expect(mockedAxios.post).toHaveBeenCalledWith(
        'http://localhost:3000/api/tryon/render',
        expect.objectContaining({ mannequinSpec: spec }),
        expect.objectContaining({
          headers: expect.objectContaining({ Authorization: 'Bearer jwt-test-token' }),
        }),
      );
      expect(result.resultImage).toBe('data:image/png;base64,iVBORw0KGgo=');
    });

    it('falls back to Supabase Edge proxy mannequin-tryon when Express is unreachable', async () => {
      const spec = makeSpec();
      mockedAxios.post = jest
        .fn()
        .mockRejectedValueOnce(new Error('ECONNREFUSED'))
        .mockResolvedValueOnce({
          data: {
            success: true,
            resultImage: 'data:image/png;base64,edgeComposite==',
            mannequinId: spec.id,
            width: 768,
            height: 1024,
            zOrder: ['top'],
            placements: [],
            diagnostics: {
              cacheHits: { mannequin: false, garments: 0 },
              timingsMs: { mannequinRender: 10, garmentPrep: 20, composite: 15, total: 45 },
              warnings: [],
            },
          },
        });

      const result = await renderMultiGarmentOutfit({
        mannequinSpec: spec,
        garments: [{ id: 't1', slot: 'top', imageUri: 'https://cdn.example.com/tee.png' }],
      });

      expect(mockedAxios.post).toHaveBeenNthCalledWith(
        2,
        'https://test.supabase.co/functions/v1/mannequin-tryon',
        expect.objectContaining({ action: 'render', mannequinSpec: spec }),
        expect.objectContaining({
          headers: expect.objectContaining({
            Authorization: 'Bearer jwt-test-token',
            apikey: 'test-key',
          }),
        }),
      );
      expect(result.resultImage).toBe('data:image/png;base64,edgeComposite==');

      // Identical render hits client LRU cache
      const cachedRender = await renderMultiGarmentOutfit({
        mannequinSpec: spec,
        garments: [{ id: 't1', slot: 'top', imageUri: 'https://cdn.example.com/tee.png' }],
      });
      expect(cachedRender.resultImage).toBe('data:image/png;base64,edgeComposite==');
      expect(cachedRender.diagnostics.timingsMs.total).toBe(0);
      expect(mockedAxios.post).toHaveBeenCalledTimes(2);
    });

    it('surfaces structured timeout error when backend and edge requests time out', async () => {
      const spec = makeSpec();
      const timeoutErr = Object.assign(new Error('timeout of 25000ms exceeded'), { code: 'ECONNABORTED' });
      mockedAxios.post = jest.fn().mockRejectedValueOnce(timeoutErr);

      await expect(
        renderMultiGarmentOutfit(
          {
            mannequinSpec: spec,
            garments: [{ id: 't-timeout', slot: 'top', imageUri: 'https://cdn.example.com/tee.png' }],
          },
          { fallbackToEdgeProxy: false },
        ),
      ).rejects.toMatchObject({
        code: 'timeout',
      });
    });
  });

  describe('clothingItemsToGarmentInputs & bodyProfileStore integration', () => {
    it('maps wardrobe items to mannequin try-on slots and persists mannequinSpec in bodyProfileStore', () => {
      const store = useBodyProfileStore.getState();
      const profile = store.createProfile('user-1');
      const spec = makeSpec();

      useBodyProfileStore.getState().setMannequinSpec(profile.id, spec);

      const updated = selectActiveProfile(useBodyProfileStore.getState());
      expect(updated?.status).toBe('ready');
      expect(updated?.bodyType).toBe('mesomorph');
      expect(updated?.height.source).toBe('photo_mannequin_v1');
      expect(updated?.measurements.chest?.source).toBe('photo_mannequin_v1');
      expect(selectActiveMannequinSpec(useBodyProfileStore.getState())?.id).toBe('mq_server_123');

      const mapped = clothingItemsToGarmentInputs([
        { id: '1', name: 'White Tee', category: 'top', subCategory: 't-shirt', imageUrl: 'https://a/1.png' },
        { id: '2', name: 'Wool Blazer', category: 'outerwear', subCategory: 'blazer', imageUrl: 'https://a/2.png' },
        { id: '3', name: 'Chinos', category: 'bottom', subCategory: 'trousers', imageUrl: 'https://a/3.png' },
        { id: '4', name: 'Loafers', category: 'shoes', subCategory: 'loafers', imageUrl: 'https://a/4.png' },
      ]);

      expect(mapped.map((g) => g.slot)).toEqual(['top', 'layer', 'bottom', 'shoes']);
    });

    it('normalizes category/subCategory schema aliases without keyword hints in name', () => {
      expect(mapCategoryToTryOnSlot('bottoms', undefined, 'Item 1')).toBe('bottom');
      expect(mapCategoryToTryOnSlot('lower_body', undefined, 'Item 2')).toBe('bottom');
      expect(mapCategoryToTryOnSlot('dresses', undefined, 'Item 3')).toBe('dress');
      expect(mapCategoryToTryOnSlot('accessories', undefined, 'Item 4')).toBe('accessory');
      expect(mapCategoryToTryOnSlot('other', undefined, 'Item 5')).toBe('accessory');
      expect(mapCategoryToTryOnSlot('tops', undefined, 'Item 6')).toBe('top');
      expect(mapCategoryToTryOnSlot('upper_body', undefined, 'Item 7')).toBe('top');
      expect(mapCategoryToTryOnSlot('coat', undefined, 'Item 8')).toBe('layer');
      expect(mapCategoryToTryOnSlot('jacket', undefined, 'Item 9')).toBe('layer');
      expect(mapCategoryToTryOnSlot('footwear', undefined, 'Item 10')).toBe('shoes');
      expect(mapCategoryToTryOnSlot(undefined, 'bottoms', 'Item 11')).toBe('bottom');
      // Avoid common fashion-noun false positives
      expect(mapCategoryToTryOnSlot(undefined, undefined, 'White Oxford Shirt')).toBe('top');
      expect(mapCategoryToTryOnSlot(undefined, undefined, 'Tailored Dress Shirt')).toBe('top');
      expect(mapCategoryToTryOnSlot(undefined, undefined, 'Charcoal Dress Pants')).toBe('bottom');
      expect(mapCategoryToTryOnSlot(undefined, undefined, 'Brown Leather Oxford')).toBe('shoes');
      expect(mapCategoryToTryOnSlot('upper_body', undefined, 'Double-Breasted Wool Blazer')).toBe('layer');
    });
  });

  describe('legacy scanService.virtualTryOn & outfitBoard compatibility', () => {
    it('routes scanService.virtualTryOn through /try-on and returns imageUrl', async () => {
      mockedAxios.post = jest.fn().mockResolvedValueOnce({
        data: {
          success: true,
          image: 'data:image/png;base64,tryonOk==',
          processingTimeMs: 42,
        },
      });

      const res = await virtualTryOn('data:image/jpeg;base64,human', 'data:image/png;base64,garment');
      expect(res.success).toBe(true);
      expect(res.imageUrl).toBe('data:image/png;base64,tryonOk==');
      expect(res.processingTime).toBe(42);
    });

    it('short-circuits immediately on 400/401/403/422/429 without retrying and preserves status/code', async () => {
      mockedAxios.isAxiosError = jest.fn().mockReturnValue(true) as never;
      for (const status of [400, 401, 403, 422, 429]) {
        mockedAxios.post = jest.fn().mockRejectedValueOnce(
          Object.assign(new Error(`HTTP ${status}`), {
            isAxiosError: true,
            response: {
              status,
              data: { error: `Rejected ${status}`, code: `CODE_${status}` },
            },
          }),
        );

        await expect(
          virtualTryOn('data:image/jpeg;base64,human', 'data:image/png;base64,garment'),
        ).rejects.toMatchObject({
          status,
          code: `CODE_${status}`,
          message: `Rejected ${status}`,
        });
        expect(mockedAxios.post).toHaveBeenCalledTimes(1);
      }
    });

    it('preserves syntheticFitDisclaimer and supports mannequin-v1 multi-item planning in outfitBoard', () => {
      const r1 = createTryOnRequest({ personAssetId: 'p', garmentVariantId: 'v1', garmentImageAssetId: 'g1', category: 'top' });
      const r2 = createTryOnRequest({ personAssetId: 'p', garmentVariantId: 'v2', garmentImageAssetId: 'g2', category: 'bottom' });
      const r3 = createTryOnRequest({ personAssetId: 'p', garmentVariantId: 'v3', garmentImageAssetId: 'g3', category: 'shoes' });

      const plan = planMultiItemTryOn([r1, r2, r3], 'mannequin-v1');
      expect(plan.planned).toHaveLength(3);
      expect(plan.skipped).toHaveLength(0);

      const un = tryOnUnavailable(r1, 'offline');
      expect(syntheticFitDisclaimer(un)).toMatch(/never feeds FitEvidence/i);
    });
  });
});
