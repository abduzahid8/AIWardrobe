import axios from 'axios';
import * as FileSystem from 'expo-file-system/legacy';
import * as ImageManipulator from 'expo-image-manipulator';
import { supabase } from '../../lib/supabase';
import useBodyProfileStore, {
  selectActiveMannequinSpec,
  selectActiveProfile,
} from '../../store/bodyProfileStore';
import {
  resolveMannequin,
  getCachedResolvedMannequin,
  prefetchMannequinViews,
  __resetMannequinResolveCacheForTests,
  viewUrls,
  tryOnMessage,
  isTryOnResult,
  clothingItemsToGarmentInputs,
  MANNEQUIN_GARMENT_JPEG_QUALITY,
  MANNEQUIN_MAX_PHOTO_WIDTH,
  MannequinServiceError,
  mapCategoryToTryOnSlot,
  normalizeGarmentForTryOn,
  renderMultiGarmentOutfit,
  sanitizeGarmentId,
  isSafeRemoteGarmentUrl,
  prepareRemoteGarmentDataUri,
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
  downloadAsync: jest.fn().mockImplementation((_url: string, dest: string) =>
    Promise.resolve({ uri: dest, status: 200 })
  ),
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
const mockedFileSystem = FileSystem as jest.Mocked<typeof FileSystem>;
const mockedManipulateAsync = ImageManipulator.manipulateAsync as jest.Mock;

const makeSpec = () => manualSpec('male', 'mesomorph', 178);

beforeEach(() => {
  jest.clearAllMocks();
  __resetMannequinResolveCacheForTests();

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
  mockedFileSystem.downloadAsync.mockImplementation((_url: string, dest: string) =>
    Promise.resolve({ uri: dest, status: 200 } as FileSystem.FileSystemDownloadResult)
  );
  mockedFileSystem.deleteAsync.mockResolvedValue(undefined);
});

describe('mannequinService', () => {
  describe('normalizeGarmentForTryOn', () => {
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

  it('rejects unexpected storage origins and preserves the authenticated bank views', async () => {
    const mannequinBucketId = makeSpec().mannequinBucketId;
    const views = { mannequinBucketId, ...viewUrls(mannequinBucketId) };
    mockedAxios.post = jest
      .fn()
      .mockResolvedValueOnce({ data: views })
      .mockResolvedValueOnce({ data: { ...views, frontUrl: 'https://fake.test/stolen' } });
    expect(await resolveMannequin(mannequinBucketId)).toEqual(viewUrls(mannequinBucketId));
    expect(getCachedResolvedMannequin('user-1', mannequinBucketId)).toEqual(viewUrls(mannequinBucketId));

    __resetMannequinResolveCacheForTests();
    await expect(resolveMannequin(mannequinBucketId)).rejects.toMatchObject({ status: 502 });
    expect(getCachedResolvedMannequin('user-1', mannequinBucketId)).toBeUndefined();
  });

  it('caches resolved mannequin views per owner, deduplicates in-flight calls, and prefetchMannequinViews never throws', async () => {
    const mannequinBucketId = makeSpec().mannequinBucketId;
    const views = { mannequinBucketId, ...viewUrls(mannequinBucketId) };
    mockedAxios.post = jest.fn().mockResolvedValue({ data: views });

    const [a, b] = await Promise.all([resolveMannequin(mannequinBucketId), resolveMannequin(mannequinBucketId)]);
    expect(a).toEqual(viewUrls(mannequinBucketId));
    expect(b).toEqual(viewUrls(mannequinBucketId));
    expect(mockedAxios.post).toHaveBeenCalledTimes(1);
    expect(getCachedResolvedMannequin('other-user', mannequinBucketId)).toBeUndefined();

    await expect(prefetchMannequinViews(mannequinBucketId)).resolves.toBeUndefined();
    expect(mockedAxios.post).toHaveBeenCalledTimes(1);
  });

  const request = {
    mannequinSpec: makeSpec(),
    photoProcessingConsent: true as const,
    garments: [
      { slot: 'top' as const, id: 'tee', name: 'White Tee', imageUri: 'https://test/tee.png' },
      { slot: 'layer' as const, id: 'hoodie', name: 'Navy Hoodie', imageUri: 'https://test/hoodie.png' },
      { slot: 'bottom' as const, id: 'pants', imageUri: 'https://test/pants.png' },
      { slot: 'shoes' as const, id: 'loafers', imageUri: 'https://test/loafers.png' },
    ],
  };
  const resultUrl =
    'https://worker.test/v1/tryon/results/private/' +
    request.mannequinSpec.mannequinBucketId +
    '/' +
    'a'.repeat(64) +
    '.webp';
  it('forwards bucket and all 4 ordered garment slots with default 4 timesteps, optional name, and accepts a private dressed URL', async () => {
    mockedAxios.post = jest.fn().mockResolvedValue({ data: { success: true, resultUrl } });
    expect((await renderMultiGarmentOutfit(request)).resultImage).toBe(resultUrl);
    const [url, payload] = mockedAxios.post.mock.calls[0];
    expect(url).toContain('/api/tryon/render');
    expect((payload as { numTimesteps: number }).numTimesteps).toBe(4);
    expect((payload as { garments: { id: string; name?: string; garmentPhotoType: string }[] }).garments).toEqual([
      expect.objectContaining({ id: 'pants', garmentPhotoType: 'auto' }),
      expect.objectContaining({ id: 'tee', name: 'White Tee', garmentPhotoType: 'auto' }),
      expect.objectContaining({ id: 'hoodie', name: 'Navy Hoodie', garmentPhotoType: 'auto' }),
      expect.objectContaining({ id: 'loafers', garmentPhotoType: 'auto' }),
    ]);
    expect(payload).not.toHaveProperty('mannequinSpec');
    expect(payload).not.toHaveProperty('mode');
  });

  it('rejects personal result URLs now that studio-only mode is enforced', () => {
    const personalUrl = 'https://worker.test/v1/tryon/results/private/personal/' + 'b'.repeat(64) + '.webp';
    expect(isTryOnResult(personalUrl, request.mannequinSpec.mannequinBucketId)).toBe(false);
  });

  it('fails over only on a missing route, keeping the same request ID', async () => {
    mockedAxios.post = jest
      .fn()
      .mockRejectedValueOnce({ response: { status: 404 } })
      .mockResolvedValueOnce({ data: { success: true, resultUrl } });
    await renderMultiGarmentOutfit(request);
    const [[, one], [target, two]] = mockedAxios.post.mock.calls;
    expect(target).toBe('https://test.supabase.co/functions/v1/mannequin-tryon');
    expect(two).toEqual({ ...(one as object), action: 'start' });
  });

  it('uses async start -> 202 poll loop and completes without hitting sync render', async () => {
    jest.useFakeTimers();
    try {
      mockedAxios.post = jest
        .fn()
        // 404 on localhost Express -> fails over to Edge start
        .mockRejectedValueOnce({ response: { status: 404 } })
        .mockResolvedValueOnce({
          status: 202,
          data: { success: true, status: 'pending', jobToken: 'tok-1.abc', retryAfterMs: 1000 },
        })
        .mockResolvedValueOnce({
          status: 202,
          data: { success: true, status: 'pending', jobToken: 'tok-1.abc', retryAfterMs: 1000 },
        })
        .mockResolvedValueOnce({
          status: 200,
          data: { success: true, status: 'completed', resultUrl },
        });

      const pending = renderMultiGarmentOutfit(request);
      await jest.advanceTimersByTimeAsync(2500);
      const res = await pending;
      expect(res.resultUrl).toBe(resultUrl);
      expect(mockedAxios.post).toHaveBeenCalledTimes(4);
      // Edge start uses <=30s timeout
      expect(mockedAxios.post.mock.calls[1][2]).toMatchObject({ timeout: 30_000 });
      expect(mockedAxios.post.mock.calls[1][1]).toMatchObject({ action: 'start' });
      // Polls use action: 'poll' and <=25s timeout
      expect(mockedAxios.post.mock.calls[2][1]).toEqual({ action: 'poll', jobToken: 'tok-1.abc' });
      expect(mockedAxios.post.mock.calls[2][2]?.timeout).toBeLessThanOrEqual(25_000);
      expect(mockedAxios.post.mock.calls[3][1]).toEqual({ action: 'poll', jobToken: 'tok-1.abc' });
    } finally {
      jest.useRealTimers();
    }
  });

  it('falls back to legacy render ONLY on 400 Invalid action (preserving requestId)', async () => {
    mockedAxios.post = jest
      .fn()
      .mockRejectedValueOnce({ response: { status: 404 } })
      .mockRejectedValueOnce({ response: { status: 400, data: { error: 'Invalid action' } } })
      .mockRejectedValueOnce({ response: { status: 404 } })
      .mockResolvedValueOnce({ data: { success: true, resultUrl } });

    const res = await renderMultiGarmentOutfit(request);
    expect(res.resultUrl).toBe(resultUrl);
    const startReqId = (mockedAxios.post.mock.calls[1][1] as { requestId: string }).requestId;
    const renderCall = mockedAxios.post.mock.calls[3][1] as { action: string; requestId: string };
    expect(renderCall.action).toBe('render');
    expect(renderCall.requestId).toBe(startReqId);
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

  it('forwards optional angle, fitIntent, and tuckPolicy and maps FRONT_RENDER_REQUIRED', async () => {
    mockedAxios.post = jest.fn().mockResolvedValue({ data: { success: true, resultUrl } });
    await renderMultiGarmentOutfit({
      ...request,
      angle: 'left34',
      fitIntent: 'slim',
      tuckPolicy: 'tucked',
    });
    const [, payload] = mockedAxios.post.mock.calls[0];
    expect(payload).toMatchObject({
      angle: 'left34',
      fitIntent: 'slim',
      tuckPolicy: 'tucked',
    });
    expect(tryOnMessage(new MannequinServiceError('Front required', 409, 'FRONT_RENDER_REQUIRED'))).toContain(
      'front view'
    );
    const fakeT = (key: string) => `translated:${key}`;
    expect(
      tryOnMessage(new MannequinServiceError('Front required', 409, 'FRONT_RENDER_REQUIRED'), fakeT)
    ).toBe('translated:mannequinTryOn.errors.frontRenderRequired');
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

  describe('remote garment transport & sanitization', () => {
    it('repairs glued Inditex query params, downloads with Accept: image/jpeg, normalizes, cleans up temp file, and forces source=user', async () => {
      mockedAxios.post = jest.fn().mockResolvedValue({ data: { success: true, resultUrl } });
      const zaraUrl = 'https://static.zara.net/photos/2025/V/0/1/p/1234/567/800/2/w/1024/1234567800_6_1_1.jpg&w=1024';

      await renderMultiGarmentOutfit({
        mannequinSpec: makeSpec(),
        photoProcessingConsent: true,
        garments: [
          {
            slot: 'top',
            id: 'shop:zara/item 1',
            name: 'Zara Linen Shirt',
            imageUri: zaraUrl,
            source: 'catalog',
          },
        ],
      });

      expect(mockedFileSystem.downloadAsync).toHaveBeenCalledTimes(1);
      const [downloadedUrl, tempDest, downloadOpts] = mockedFileSystem.downloadAsync.mock.calls[0];
      expect(downloadedUrl).toContain('https://static.zara.net/');
      expect(downloadedUrl).toContain('.jpg?w=');
      expect(downloadedUrl).not.toContain('.jpg&w=');
      expect(tempDest).toBe('file:///tmp/tryon-garment-f74e1265-4e31-4f4e-9db3-9bc5a995e72f.img');
      expect(downloadOpts).toEqual({ headers: { Accept: 'image/jpeg' } });
      expect(mockedFileSystem.deleteAsync).toHaveBeenCalledWith(tempDest, { idempotent: true });

      const [, payload] = mockedAxios.post.mock.calls[0];
      expect((payload as { garments: Array<{ id: string; source: string; imageUri: string }> }).garments).toEqual([
        expect.objectContaining({
          id: 'shop_zara_item_1',
          source: 'user',
          imageUri: 'data:image/jpeg;base64,bm9ybWFsaXplZA==',
        }),
      ]);
    });

    it('rejects non-HTTPS, localhost, credentials, non-443 ports, and IP-literal URLs with INVALID_INPUT without downloading', async () => {
      const unsafeUrls = [
        'http://static.zara.net/shirt.jpg',
        'https://localhost/shirt.jpg',
        'https://api.localhost/shirt.jpg',
        'https://printer.local/shirt.jpg',
        'https://metadata.internal/shirt.jpg',
        'https://127.0.0.1/shirt.jpg',
        'https://169.254.169.254/latest/meta-data',
        'https://[::1]/shirt.jpg',
        'https://2130706433/shirt.jpg',
        'https://user:pass@cdn.example.com/shirt.jpg',
        'https://cdn.example.com:8443/shirt.jpg',
        'not-a-url',
      ];

      for (const badUrl of unsafeUrls) {
        expect(isSafeRemoteGarmentUrl(badUrl)).toBeNull();
        await expect(prepareRemoteGarmentDataUri(badUrl)).rejects.toMatchObject({
          status: 400,
          code: 'INVALID_INPUT',
        });
      }
      expect(mockedFileSystem.downloadAsync).not.toHaveBeenCalled();
    });

    it('sanitizes non-alphanumeric garment IDs and falls back when empty', () => {
      expect(sanitizeGarmentId('shop:zara/item 1', 0)).toBe('shop_zara_item_1');
      expect(sanitizeGarmentId('   ', 3)).toBe('garment_3');
      expect(sanitizeGarmentId('a'.repeat(200), 1)).toHaveLength(128);
    });

    it('preserves current-project wardrobe-images URLs, file:// cross-account GARMENT_NOT_OWNED, and asset://basic_* studio items', async () => {
      const ownerId = '11111111-1111-4111-8111-111111111111';
      const otherOwnerId = '22222222-2222-4222-8222-222222222222';
      (supabase.auth.getSession as jest.Mock).mockResolvedValue({
        data: { session: { access_token: 'jwt-test-token', user: { id: ownerId } } },
        error: null,
      });
      mockedAxios.post = jest.fn().mockResolvedValue({ data: { success: true, resultUrl } });

      const wardrobeUrl = `https://test.supabase.co/storage/v1/object/authenticated/wardrobe-images/${ownerId}/33333333-3333-4333-8333-333333333333.jpg`;
      await renderMultiGarmentOutfit({
        mannequinSpec: makeSpec(),
        photoProcessingConsent: true,
        garments: [
          { slot: 'top', id: 'wardrobe-top', imageUri: wardrobeUrl },
          { slot: 'bottom', id: 'studio-pants', imageUri: 'asset://basic_navy_chinos.png', source: 'catalog' },
        ],
      });

      expect(mockedFileSystem.downloadAsync).not.toHaveBeenCalled();
      const [, payload] = mockedAxios.post.mock.calls[0];
      expect((payload as { garments: Array<{ id: string; source: string; imageUri: string }> }).garments).toEqual([
        expect.objectContaining({
          id: 'studio-pants',
          source: 'catalog',
          imageUri: 'asset://basic_navy_chinos.png',
        }),
        expect.objectContaining({
          id: 'wardrobe-top',
          source: 'user',
          imageUri: wardrobeUrl,
        }),
      ]);

      await expect(
        renderMultiGarmentOutfit({
          mannequinSpec: makeSpec(),
          photoProcessingConsent: true,
          garments: [
            {
              slot: 'top',
              id: 'foreign-file',
              imageUri: `file:///tmp/aiwardrobe-pending-media/${otherOwnerId}/44444444-4444-4444-8444-444444444444.jpg`,
            },
          ],
        })
      ).rejects.toMatchObject({ status: 403, code: 'GARMENT_NOT_OWNED' });
    });
  });
});
