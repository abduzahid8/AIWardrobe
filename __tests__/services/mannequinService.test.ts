import { Alert } from 'react-native';
import axios from 'axios';
import * as ImageManipulator from 'expo-image-manipulator';
import { supabase } from '../../lib/supabase';
import useBodyProfileStore, {
  selectActiveMannequinSpec,
  selectActiveProfile,
} from '../../store/bodyProfileStore';
import {
  consentToPhotoAnalysis,
  resolveMannequin,
  viewUrls,
  tryOnMessage,
  isTryOnResult,
  clothingItemsToGarmentInputs,
  deriveMannequinFromPhoto,
  MANNEQUIN_GARMENT_JPEG_QUALITY,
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
import { manualSpec } from '../../src/services/mannequinFit';
jest.mock('expo-crypto', () => ({ randomUUID: () => 'f74e1265-4e31-4f4e-9db3-9bc5a995e72f' }));

jest.mock('axios');
jest.mock('expo-file-system/legacy', () => ({
  cacheDirectory: 'file:///tmp/',
  deleteAsync: jest.fn().mockResolvedValue(undefined),
}));
jest.mock('../../src/config/env', () => ({
  __esModule: true,
  Config: {
    supabase: { url: 'https://test.supabase.co', anonKey: 'test-key' },
    api: {
      tryonWorkerUrl: 'https://worker.test',
      url: 'http://localhost:3000',
      alicevisionUrl: 'http://localhost:5050',
    },
  },
  default: {
    supabase: { url: 'https://test.supabase.co', anonKey: 'test-key' },
    api: {
      tryonWorkerUrl: 'https://worker.test',
      url: 'http://localhost:3000',
      alicevisionUrl: 'http://localhost:5050',
    },
  },
}));
jest.mock('expo-image-manipulator', () => ({
  manipulateAsync: jest.fn(),
  SaveFormat: { JPEG: 'jpeg', PNG: 'png', WEBP: 'webp' },
}));

const mockedAxios = axios as jest.Mocked<typeof axios>;
const mockedManipulateAsync = ImageManipulator.manipulateAsync as jest.Mock;

const makeSpec = () => manualSpec('male', 'mesomorph', 178);

beforeEach(() => {
  jest.clearAllMocks();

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
        }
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
        })
      );
      expect(res.height).toBe(1024);
      expect(res.base64).toBe('c3RlcDI=');
      const { deleteAsync } = jest.requireMock('expo-file-system/legacy');
      expect(deleteAsync).toHaveBeenCalledTimes(2);
      expect(deleteAsync).not.toHaveBeenCalledWith('file:///DCIM/tall.jpg', expect.anything());
    });

    it('compresses garment photos to JPEG 0.88 in normalizeGarmentForTryOn', async () => {
      mockedManipulateAsync.mockResolvedValueOnce({
        uri: 'file:///tmp/shirt.jpg',
        width: 720,
        height: 960,
        base64: 'anBlZ2RhdGE=',
      });

      const res = await normalizeGarmentForTryOn('file:///bundle/basic_white_tshirt.png');
      expect(mockedManipulateAsync).toHaveBeenCalledWith(
        'file:///bundle/basic_white_tshirt.png',
        [{ resize: { width: MANNEQUIN_MAX_PHOTO_WIDTH } }],
        expect.objectContaining({
          compress: MANNEQUIN_GARMENT_JPEG_QUALITY,
          format: ImageManipulator.SaveFormat.JPEG,
          base64: true,
        })
      );
      expect(res.dataUri).toBe('data:image/jpeg;base64,anBlZ2RhdGE=');
    });
  });

  it('sends only an explicitly consented photo and selected model to CPU derivation', async () => {
    const bodySpec = { ...makeSpec(), source: 'mediapipe_cpu' };
    mockedAxios.post = jest.fn().mockResolvedValue({ data: { success: true, bodySpec } });
    const result = await deriveMannequinFromPhoto({
      photoUri: 'file:///photo.jpg',
      genderModel: 'male',
      photoProcessingConsent: true,
    });
    expect(result.bodySpec).toEqual(bodySpec);
    expect(mockedAxios.post).toHaveBeenCalledWith(
      'http://localhost:3000/api/mannequin/derive',
      expect.objectContaining({
        photoProcessingConsent: true,
        genderModel: 'male',
        useVlmRefinement: false,
        photoBase64: 'data:image/jpeg;base64,bm9ybWFsaXplZA==',
      }),
      expect.objectContaining({
        headers: expect.objectContaining({ Authorization: 'Bearer jwt-test-token' }),
      })
    );
  });

  it('rejects unexpected storage origins and preserves the authenticated bank views', async () => {
    const mannequinBucketId = makeSpec().mannequinBucketId;
    const views = { mannequinBucketId, ...viewUrls(mannequinBucketId) };
    mockedAxios.post = jest
      .fn()
      .mockResolvedValueOnce({ data: views })
      .mockResolvedValueOnce({ data: { ...views, frontUrl: 'https://fake.test/stolen' } });
    expect(await resolveMannequin(mannequinBucketId)).toEqual(viewUrls(mannequinBucketId));
    await expect(resolveMannequin(mannequinBucketId)).rejects.toMatchObject({ status: 502 });
  });

  const request = {
    mannequinSpec: makeSpec(),
    photoProcessingConsent: true as const,
    garments: [
      { slot: 'top' as const, id: 'tee', imageUri: 'https://test/tee.png' },
      { slot: 'layer' as const, id: 'hoodie', imageUri: 'https://test/hoodie.png' },
      { slot: 'bottom' as const, id: 'pants', imageUri: 'https://test/pants.png' },
    ],
  };
  const resultUrl =
    'https://worker.test/v1/tryon/results/private/' +
    request.mannequinSpec.mannequinBucketId +
    '/' +
    'a'.repeat(64) +
    '.webp';
  it('forwards only bucket and active garments with default 16 timesteps and accepts a private dressed URL', async () => {
    mockedAxios.post = jest.fn().mockResolvedValue({ data: { success: true, resultUrl } });
    expect((await renderMultiGarmentOutfit(request)).resultImage).toBe(resultUrl);
    const [url, payload] = mockedAxios.post.mock.calls[0];
    expect(url).toContain('/api/tryon/render');
    expect((payload as { numTimesteps: number }).numTimesteps).toBe(16);
    expect((payload as { mode: string }).mode).toBe('studio');
    expect((payload as { garments: { id: string; garmentPhotoType: string }[] }).garments).toEqual([
      expect.objectContaining({ id: 'pants', garmentPhotoType: 'auto' }),
      expect.objectContaining({ id: 'hoodie', garmentPhotoType: 'auto' }),
    ]);
    expect(payload).not.toHaveProperty('mannequinSpec');
  });

  it('supports personal photo mode and accepts personal result URLs', async () => {
    const personalUrl = 'https://worker.test/v1/tryon/results/private/personal/' + 'b'.repeat(64) + '.webp';
    expect(isTryOnResult(personalUrl, request.mannequinSpec.mannequinBucketId)).toBe(true);
    mockedAxios.post = jest.fn().mockResolvedValue({ data: { success: true, resultUrl: personalUrl } });
    const res = await renderMultiGarmentOutfit({
      mannequinSpec: makeSpec(),
      mode: 'personal',
      personPhotoUri: 'file:///DCIM/me.jpg',
      photoProcessingConsent: true,
      garments: [{ slot: 'top', id: 'basic_white_tshirt', imageUri: 'asset://basic_white_tshirt', source: 'catalog' }],
    });
    expect(res.resultUrl).toBe(personalUrl);
    const [, payload] = mockedAxios.post.mock.calls[0];
    expect((payload as { mode: string; personPhotoBase64: string; garments: { garmentPhotoType: string }[] })).toMatchObject({
      mode: 'personal',
      personPhotoBase64: 'data:image/jpeg;base64,bm9ybWFsaXplZA==',
      garments: [expect.objectContaining({ garmentPhotoType: 'flat-lay' })],
    });
  });

  it('fails over only on a missing route, keeping the same request ID', async () => {
    mockedAxios.post = jest
      .fn()
      .mockRejectedValueOnce({ response: { status: 404 } })
      .mockResolvedValueOnce({ data: { success: true, resultUrl } });
    await renderMultiGarmentOutfit(request);
    const [[, one], [target, two]] = mockedAxios.post.mock.calls;
    expect(target).toBe('https://test.supabase.co/functions/v1/mannequin-tryon');
    expect(two).toEqual({ ...(one as object), action: 'render' });
  });

  it('never retries a timeout that may already have consumed GPU credit', async () => {
    mockedAxios.post = jest.fn().mockRejectedValue({ code: 'ECONNABORTED' });
    await expect(renderMultiGarmentOutfit(request)).rejects.toMatchObject({ status: 504, code: 'timeout' });
    expect(mockedAxios.post).toHaveBeenCalledTimes(1);
  });

  it.each([
    ['DAILY_QUOTA_EXCEEDED', 'midnight UTC'],
    ['MONTHLY_BUDGET_EXCEEDED', 'monthly'],
    ['RATE_LIMITED', 'minute'],
  ])('distinguishes %s from other HTTP 429 responses', (code, phrase) => {
    expect(tryOnMessage(new MannequinServiceError('limited', 429, code))).toContain(phrase);
  });

  it('uses translator callback in tryOnMessage when provided', () => {
    const fakeT = (key: string) => `translated:${key}`;
    expect(tryOnMessage(new MannequinServiceError('limited', 429, 'DAILY_QUOTA_EXCEEDED'), fakeT)).toBe(
      'translated:mannequinTryOn.errors.dailyQuotaExceeded'
    );
  });

  describe('clothingItemsToGarmentInputs & bodyProfileStore integration', () => {
    it('maps wardrobe items to mannequin try-on slots and persists mannequinSpec in bodyProfileStore', () => {
      const store = useBodyProfileStore.getState();
      const profile = store.createProfile('user-1');
      const spec = makeSpec();

      useBodyProfileStore.getState().setMannequinSpec(profile.id, spec);

      const updated = selectActiveProfile(useBodyProfileStore.getState());
      expect(updated?.status).toBe('ready');
      expect(updated?.height).toEqual(profile.height);
      expect(updated?.measurements).toEqual(profile.measurements);
      expect(updated?.gender).toBeUndefined();
      expect(selectActiveMannequinSpec(useBodyProfileStore.getState())).toEqual(spec);

      const mapped = clothingItemsToGarmentInputs([
        { id: '1', name: 'White Tee', category: 'top', subCategory: 't-shirt', imageUrl: 'https://a/1.png' },
        {
          id: '2',
          name: 'Wool Blazer',
          category: 'outerwear',
          subCategory: 'blazer',
          imageUrl: 'https://a/2.png',
        },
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

      const res = await virtualTryOn('data:image/jpeg;base64,human', 'data:image/png;base64,garment', {
        photoProcessingConsent: true,
        genderModel: 'male',
      });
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
          })
        );

        await expect(
          virtualTryOn('data:image/jpeg;base64,human', 'data:image/png;base64,garment', {
            photoProcessingConsent: true,
            genderModel: 'male',
          })
        ).rejects.toMatchObject({
          status,
          code: `CODE_${status}`,
          message: `Rejected ${status}`,
        });
        expect(mockedAxios.post).toHaveBeenCalledTimes(1);
      }
    });

    it('preserves syntheticFitDisclaimer and supports mannequin-v1 multi-item planning in outfitBoard', () => {
      const r1 = createTryOnRequest({
        personAssetId: 'p',
        garmentVariantId: 'v1',
        garmentImageAssetId: 'g1',
        category: 'top',
      });
      const r2 = createTryOnRequest({
        personAssetId: 'p',
        garmentVariantId: 'v2',
        garmentImageAssetId: 'g2',
        category: 'bottom',
      });
      const r3 = createTryOnRequest({
        personAssetId: 'p',
        garmentVariantId: 'v3',
        garmentImageAssetId: 'g3',
        category: 'shoes',
      });

      const plan = planMultiItemTryOn([r1, r2, r3], 'mannequin-v1');
      expect(plan.planned).toHaveLength(3);
      expect(plan.skipped).toHaveLength(0);

      const un = tryOnUnavailable(r1, 'offline');
      expect(syntheticFitDisclaimer(un)).toMatch(/never feeds FitEvidence/i);
    });
  });

  describe('consentToPhotoAnalysis', () => {
    it('uses clean English defaults without OpenRouter wording when t is omitted', async () => {
      const alertSpy = jest.spyOn(Alert, 'alert').mockImplementation((_title, _msg, buttons) => {
        buttons?.find((b) => b.text === 'Male model')?.onPress?.();
      });

      const result = await consentToPhotoAnalysis(true);

      expect(result).toBe('male');
      expect(alertSpy).toHaveBeenCalledTimes(1);
      const [title, message, buttons] = alertSpy.mock.calls[0];
      expect(title).toBe('Choose your 3D model');
      expect(message).not.toMatch(/OpenRouter/i);
      expect(buttons?.map((b) => b.text)).toEqual(['Cancel', 'Male model', 'Female model']);
      alertSpy.mockRestore();
    });

    it('uses localized strings from t when provided', async () => {
      const translations: Record<string, string> = {
        'mannequinTryOn.photoConsentTitle': 'Выберите 3D-модель',
        'mannequinTryOn.photoConsentBody': 'Локализованный текст согласия.',
        'mannequinTryOn.cancel': 'Отмена',
        'mannequinTryOn.maleModel': 'Мужская модель',
        'mannequinTryOn.femaleModel': 'Женская модель',
      };
      const t = (key: string, defaultValue?: string) => translations[key] ?? defaultValue ?? key;
      const alertSpy = jest.spyOn(Alert, 'alert').mockImplementation((_title, _msg, buttons) => {
        buttons?.find((b) => b.text === 'Женская модель')?.onPress?.();
      });

      const result = await consentToPhotoAnalysis(false, t);

      expect(result).toBe('female');
      const [title, message, buttons] = alertSpy.mock.calls[0];
      expect(title).toBe('Выберите 3D-модель');
      expect(message).toBe('Локализованный текст согласия.');
      expect(buttons?.map((b) => b.text)).toEqual(['Отмена', 'Мужская модель', 'Женская модель']);
      alertSpy.mockRestore();
    });
  });
});
