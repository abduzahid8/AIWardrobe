import { encode as encodeBase64 } from 'base64-arraybuffer';
import { authEvents } from '../../store/authEvents';
import {
  ENHANCE_MAX_PIXELS,
  ENHANCE_MAX_RAW_BYTES,
  ENHANCE_NORMALIZE_JPEG_COMPRESS,
  flushPendingItemCreateBeforeSave,
  prepareEnhancePhotoPayload,
} from '../../src/services/enhancePhotoInput';

const OWNER_ID = '11111111-1111-4111-8111-111111111111';
const CLOUD_HEIC_URL = `https://test.supabase.co/storage/v1/object/authenticated/wardrobe-images/${OWNER_ID}/33333333-3333-4333-8333-333333333333/original.heic`;

const mockGetInfoAsync = jest.fn();
const mockReadAsStringAsync = jest.fn();
const mockWriteAsStringAsync = jest.fn();
const mockDownloadAsync = jest.fn();
const mockDeleteAsync = jest.fn();
const mockManipulateAsync = jest.fn();
const mockSyncToServer = jest.fn();

let mockPendingActions: Array<{ id: string; type: string; payload: Record<string, unknown> }> = [];
let mockIncludeGetInfoAsync = true;

jest.mock('expo-file-system/legacy', () => ({
  cacheDirectory: 'file:///cache/',
  documentDirectory: 'file:///docs/',
  get getInfoAsync() {
    return mockIncludeGetInfoAsync
      ? (...args: unknown[]) => mockGetInfoAsync(...args)
      : undefined;
  },
  readAsStringAsync: (...args: unknown[]) => mockReadAsStringAsync(...args),
  writeAsStringAsync: (...args: unknown[]) => mockWriteAsStringAsync(...args),
  downloadAsync: (...args: unknown[]) => mockDownloadAsync(...args),
  deleteAsync: (...args: unknown[]) => mockDeleteAsync(...args),
}));

jest.mock('expo-image-manipulator', () => ({
  SaveFormat: { JPEG: 'jpeg', PNG: 'png' },
  manipulateAsync: (...args: unknown[]) => mockManipulateAsync(...args),
}));

jest.mock('../../store/auth', () => ({
  __esModule: true,
  default: {
    getState: () => ({
      user: { id: OWNER_ID },
      session: { user: { id: OWNER_ID }, access_token: 'owner-token' },
    }),
  },
}));

jest.mock('../../store/wardrobeStore', () => ({
  __esModule: true,
  default: {
    getState: () => ({
      pendingActions: mockPendingActions,
      syncToServer: mockSyncToServer,
    }),
  },
}));

describe('prepareEnhancePhotoPayload', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    authEvents.emitLogin(OWNER_ID);
    mockIncludeGetInfoAsync = true;
    mockPendingActions = [];
    mockSyncToServer.mockResolvedValue(undefined);
    mockGetInfoAsync.mockResolvedValue({ exists: true, isDirectory: false, size: 1_500_000 });
    mockReadAsStringAsync.mockResolvedValue('RAW_LOSSLESS_JPEG_BASE64');
    mockWriteAsStringAsync.mockResolvedValue(undefined);
    mockDownloadAsync.mockImplementation(async (_url: string, dest: string) => ({
      uri: dest,
      status: 200,
    }));
    mockDeleteAsync.mockResolvedValue(undefined);
    mockManipulateAsync.mockResolvedValue({
      uri: 'file:///cache/manipulated-1.jpg',
      width: 2400,
      height: 3200,
      base64: 'NORMALIZED_JPEG_96_BASE64',
    });
  });

  test('reads <=7MB and <=24MP JPEG/PNG directly without recompression', async () => {
    const getSizeFn = jest.fn((_uri, onSuccess) => onSuccess?.(3000, 4000));

    const payload = await prepareEnhancePhotoPayload('file:///camera/shirt.jpg', { getSizeFn });

    expect(payload).toBe('RAW_LOSSLESS_JPEG_BASE64');
    expect(mockGetInfoAsync).toHaveBeenCalledWith('file:///camera/shirt.jpg', { size: true });
    expect(mockReadAsStringAsync).toHaveBeenCalledWith('file:///camera/shirt.jpg', {
      encoding: 'base64',
    });
    expect(mockManipulateAsync).not.toHaveBeenCalled();
    expect(mockDeleteAsync).not.toHaveBeenCalled();
  });

  test('degrades gracefully when getInfoAsync and getSize are omitted in partial mocks', async () => {
    mockIncludeGetInfoAsync = false;

    const payload = await prepareEnhancePhotoPayload('file:///camera/coat.png', {
      getSizeFn: undefined,
    });

    expect(payload).toBe('RAW_LOSSLESS_JPEG_BASE64');
    expect(mockManipulateAsync).not.toHaveBeenCalled();
  });

  test.each(['file:///camera/IMG_0042.HEIC', 'file:///camera/garment.heif', 'file:///camera/item.webp'])(
    'normalizes %s to high-quality JPEG 0.96 without resizing when within 24MP & 7MB, and cleans up temp copy',
    async (sourceUri) => {
      const getSizeFn = jest.fn((_uri, onSuccess) => onSuccess?.(3024, 4032));

      const payload = await prepareEnhancePhotoPayload(sourceUri, { getSizeFn });

      expect(payload).toBe('NORMALIZED_JPEG_96_BASE64');
      expect(mockManipulateAsync).toHaveBeenCalledWith(
        sourceUri,
        [],
        {
          compress: ENHANCE_NORMALIZE_JPEG_COMPRESS,
          format: 'jpeg',
          base64: true,
        },
      );
      // Original file is never read raw or deleted; only the temporary normalized output is deleted.
      expect(mockReadAsStringAsync).not.toHaveBeenCalledWith(sourceUri, expect.anything());
      expect(mockDeleteAsync).toHaveBeenCalledWith('file:///cache/manipulated-1.jpg', {
        idempotent: true,
      });
      expect(mockDeleteAsync).not.toHaveBeenCalledWith(sourceUri, expect.anything());
    },
  );

  test('resizes >24MP photos (e.g. 48MP 8000x6000) just enough to fit <=24MP and cleans up temp files even on error', async () => {
    const getSizeFn = jest.fn((_uri, onSuccess) => onSuccess?.(8000, 6000));

    const payload = await prepareEnhancePhotoPayload('file:///camera/pro-raw-48mp.jpg', {
      getSizeFn,
    });

    expect(payload).toBe('NORMALIZED_JPEG_96_BASE64');
    expect(mockManipulateAsync).toHaveBeenCalledTimes(1);
    const [calledUri, actions, saveOptions] = mockManipulateAsync.mock.calls[0];
    expect(calledUri).toBe('file:///camera/pro-raw-48mp.jpg');
    expect(saveOptions).toEqual({
      compress: ENHANCE_NORMALIZE_JPEG_COMPRESS,
      format: 'jpeg',
      base64: true,
    });
    expect(actions).toHaveLength(1);
    const targetWidth = actions[0].resize.width;
    const resultingHeight = Math.round((6000 * targetWidth) / 8000);
    expect(targetWidth * resultingHeight).toBeLessThanOrEqual(ENHANCE_MAX_PIXELS);
    expect(targetWidth * resultingHeight).toBeGreaterThan(23_900_000);
    expect(mockDeleteAsync).toHaveBeenCalledWith('file:///cache/manipulated-1.jpg', {
      idempotent: true,
    });
  });

  test('steps down oversized >7MB photos progressively if first JPEG pass still exceeds 7MB and cleans up all temp files', async () => {
    mockGetInfoAsync.mockResolvedValueOnce({
      exists: true,
      isDirectory: false,
      size: ENHANCE_MAX_RAW_BYTES + 2_500_000,
    });
    const getSizeFn = jest.fn((_uri, onSuccess) => onSuccess?.(4000, 5000));

    // Pass 1 produces ~7.5MB decoded (~10,000,000 base64 chars), Pass 2 fits <7MB
    const oversizedPass1B64 = 'A'.repeat(10_000_000);
    mockManipulateAsync
      .mockResolvedValueOnce({
        uri: 'file:///cache/pass-1.jpg',
        width: 4000,
        height: 5000,
        base64: oversizedPass1B64,
      })
      .mockResolvedValueOnce({
        uri: 'file:///cache/pass-2.jpg',
        width: 3200,
        height: 4000,
        base64: 'FITS_UNDER_7MB_BASE64',
      });

    const payload = await prepareEnhancePhotoPayload('file:///camera/dense-knit.png', {
      getSizeFn,
    });

    expect(payload).toBe('FITS_UNDER_7MB_BASE64');
    expect(mockManipulateAsync).toHaveBeenCalledTimes(2);
    expect(mockManipulateAsync.mock.calls[0][1]).toEqual([]);
    expect(mockManipulateAsync.mock.calls[1][1][0].resize.height).toBeLessThan(5000);
    expect(mockDeleteAsync).toHaveBeenCalledWith('file:///cache/pass-1.jpg', { idempotent: true });
    expect(mockDeleteAsync).toHaveBeenCalledWith('file:///cache/pass-2.jpg', { idempotent: true });
  });

  test('normalizes disguised WebP bytes inside a .jpg path via magic-byte check', async () => {
    // RIFF....WEBP header (16 bytes)
    const riffWebpHeader = new Uint8Array([
      0x52, 0x49, 0x46, 0x46, 0x24, 0x00, 0x00, 0x00,
      0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38, 0x20,
    ]);
    mockReadAsStringAsync.mockResolvedValueOnce(encodeBase64(riffWebpHeader.buffer));

    const payload = await prepareEnhancePhotoPayload('file:///downloaded/catalog.jpg');

    expect(payload).toBe('NORMALIZED_JPEG_96_BASE64');
    expect(mockManipulateAsync).toHaveBeenCalledTimes(1);
    expect(mockDeleteAsync).toHaveBeenCalledWith('file:///cache/manipulated-1.jpg', {
      idempotent: true,
    });
  });

  test('downloads private cloud HEIC with auth headers, normalizes to JPEG, and deletes both temp files', async () => {
    const payload = await prepareEnhancePhotoPayload(CLOUD_HEIC_URL, {
      cachePrefix: 'detail-enhance-src',
      getSizeFn: (_uri, onSuccess) => onSuccess?.(2000, 2500),
    });

    expect(payload).toBe('NORMALIZED_JPEG_96_BASE64');
    expect(mockDownloadAsync).toHaveBeenCalledWith(
      CLOUD_HEIC_URL,
      expect.stringMatching(/^file:\/\/\/cache\/detail-enhance-src-.*\.heic$/),
      { headers: { Authorization: 'Bearer owner-token' } },
    );
    const downloadedTempUri = mockDownloadAsync.mock.calls[0][1];
    expect(mockManipulateAsync).toHaveBeenCalledWith(
      downloadedTempUri,
      [],
      {
        compress: ENHANCE_NORMALIZE_JPEG_COMPRESS,
        format: 'jpeg',
        base64: true,
      },
    );
    expect(mockDeleteAsync).toHaveBeenCalledWith('file:///cache/manipulated-1.jpg', {
      idempotent: true,
    });
    expect(mockDeleteAsync).toHaveBeenCalledWith(downloadedTempUri, { idempotent: true });
  });

  test('passes small JPEG data: URI through untouched and normalizes WebP data: URI via temp file', async () => {
    const jpegDataUri = 'data:image/jpeg;base64,/9j/4AAQSkZJRg==';
    await expect(prepareEnhancePhotoPayload(jpegDataUri)).resolves.toBe(jpegDataUri);
    expect(mockManipulateAsync).not.toHaveBeenCalled();

    const webpDataUri = 'data:image/webp;base64,UklGRiQAAABXRUJQVlA4IBgAAAAwAQCdASoBAAEAAQAcJaQAA3AA/v3AgAA=';
    await expect(prepareEnhancePhotoPayload(webpDataUri)).resolves.toBe('NORMALIZED_JPEG_96_BASE64');
    expect(mockWriteAsStringAsync).toHaveBeenCalledTimes(1);
    const tempDataInputUri = mockWriteAsStringAsync.mock.calls[0][0];
    expect(mockDeleteAsync).toHaveBeenCalledWith('file:///cache/manipulated-1.jpg', {
      idempotent: true,
    });
    expect(mockDeleteAsync).toHaveBeenCalledWith(tempDataInputUri, { idempotent: true });
  });
});

describe('flushPendingItemCreateBeforeSave', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    mockPendingActions = [];
    mockSyncToServer.mockResolvedValue(undefined);
  });

  test('awaits syncToServer when pendingActions has an unsynced add_item for itemId', async () => {
    mockPendingActions = [
      { id: 'act-1', type: 'add_item', payload: { id: 'item-unsynced' } },
    ];

    await flushPendingItemCreateBeforeSave('item-unsynced');

    expect(mockSyncToServer).toHaveBeenCalledTimes(1);
  });

  test('does not invoke syncToServer when itemId has no pending add_item', async () => {
    mockPendingActions = [
      { id: 'act-1', type: 'add_item', payload: { id: 'other-item' } },
      { id: 'act-2', type: 'update_item', payload: { itemId: 'target-item', isFavorite: true } },
    ];

    await flushPendingItemCreateBeforeSave('target-item');

    expect(mockSyncToServer).not.toHaveBeenCalled();
  });
});
