import { Platform } from 'react-native';
import { saveClothingEdits, saveClothingMediaUpdate } from '../../src/services/clothingEditorService';
import { stageNativeWardrobeImage, removePendingWardrobeImage } from '../../src/services/pendingWardrobeMedia';
import { createNativeWardrobeThumbnail } from '../../src/services/wardrobeThumbnail';
import { uploadWardrobeImage } from '../../src/services/wardrobeMedia';
import { authEvents } from '../../store/authEvents';
const mockSession = jest.fn();
const mockUpdate = jest.fn();
const mockEq = jest.fn();
const mockSingle = jest.fn();
jest.mock('../../lib/supabase', () => ({ supabase: {
  auth: { getSession: () => mockSession() },
  from: () => ({ update: mockUpdate }),
} }));
jest.mock('../../src/config/env', () => ({ Config: { supabase: { url: 'https://storage.test' } } }));
jest.mock('../../src/services/pendingWardrobeMedia', () => ({
  stageNativeWardrobeImage: jest.fn(),
  removePendingWardrobeImage: jest.fn().mockResolvedValue(undefined),
}));
jest.mock('../../src/services/wardrobeThumbnail', () => ({
  createNativeWardrobeThumbnail: jest.fn(),
}));
jest.mock('../../src/services/wardrobeMedia', () => ({
  ...jest.requireActual('../../src/services/wardrobeMedia'),
  uploadWardrobeImage: jest.fn(),
}));
beforeEach(() => {
  jest.clearAllMocks();
  authEvents.emitLogin('owner');
  mockSession.mockResolvedValue({ data: { session: { user: { id: 'owner' } } }, error: null });
  mockUpdate.mockReturnValue({ eq: mockEq });
  mockEq.mockReturnValue({ eq: mockEq, select: () => ({ single: mockSingle }) });
  mockSingle.mockResolvedValue({ data: { id: 'item' }, error: null });
});

test('persists only editable fields, maps DB columns and requires owner/id confirmation', async () => {
  await expect(saveClothingEdits('item', { category: 'bottom', subCategory: 'bottoms', primaryColor: 'Black',
    colorHex: '#000000', seasons: ['winter'], occasions: ['work'], userId: 'forged-owner', wearCount: 999 })).resolves.toEqual({ id: 'item' });
  expect(mockUpdate).toHaveBeenCalledWith(expect.objectContaining({ category: 'bottom', sub_category: 'bottoms', type: 'bottoms', primary_color: 'Black', color_hex: '#000000', seasons: ['winter'], occasions: ['work'] }));
  expect(mockUpdate.mock.calls[0][0]).not.toHaveProperty('user_id');
  expect(mockUpdate.mock.calls[0][0]).not.toHaveProperty('wear_count');
  expect(mockEq).toHaveBeenCalledWith('user_id', 'owner');
  expect(mockEq).toHaveBeenCalledWith('id', 'item');
});

test('returned Supabase errors reject and zero-row results never count as success', async () => {
  mockSingle.mockResolvedValueOnce({ data: null, error: new Error('denied') });
  await expect(saveClothingEdits('item', {})).rejects.toThrow('denied');
  mockSingle.mockResolvedValueOnce({ data: null, error: null });
  await expect(saveClothingEdits('item', {})).rejects.toThrow('not confirmed');
});

test('missing session does not issue a table update', async () => {
  mockSession.mockResolvedValueOnce({ data: { session: null }, error: null });
  await expect(saveClothingEdits('item', {})).rejects.toThrow('Signed-in');
  expect(mockUpdate).not.toHaveBeenCalled();
});

describe('saveClothingMediaUpdate', () => {
  const ownerUuid = '11111111-1111-4111-8111-111111111111';
  const otherUuid = '22222222-2222-4222-8222-222222222222';
  const itemId = 'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa';
  const platformDescriptor = Object.getOwnPropertyDescriptor(Platform, 'OS')!;

  beforeEach(() => {
    authEvents.emitLogin(ownerUuid);
    mockSession.mockResolvedValue({ data: { session: { user: { id: ownerUuid } } }, error: null });
    mockSingle.mockResolvedValue({ data: { id: itemId }, error: null });
    Object.defineProperty(Platform, 'OS', { configurable: true, value: 'ios' });
    (stageNativeWardrobeImage as jest.Mock).mockResolvedValue(
      `file:///Documents/aiwardrobe-pending-media/${ownerUuid}/${itemId}.jpg`
    );
    (createNativeWardrobeThumbnail as jest.Mock).mockResolvedValue(
      `file:///Documents/aiwardrobe-pending-media/${ownerUuid}/thumb-${itemId}.jpg`
    );
    (uploadWardrobeImage as jest.Mock).mockImplementation(
      async (uid: string, objectId: string, _uri: string, _mime: unknown, variant: string) =>
        `https://storage.test/storage/v1/object/authenticated/wardrobe-images/${uid}/${objectId}/${variant}.jpg`
    );
  });

  afterEach(() => {
    Object.defineProperty(Platform, 'OS', platformDescriptor);
  });

  test('stages full-res + 512px thumbnail, uploads in parallel to a new versioned UUID, updates DB, and cleans staged files', async () => {
    const result = await saveClothingMediaUpdate(itemId, 'file:///cache/enhanced.jpg');
    expect(stageNativeWardrobeImage).toHaveBeenCalledWith(ownerUuid, expect.stringMatching(/^[0-9a-f-]{36}$/i), 'file:///cache/enhanced.jpg');
    expect(createNativeWardrobeThumbnail).toHaveBeenCalledWith(
      ownerUuid,
      expect.stringMatching(/^[0-9a-f-]{36}$/i),
      `file:///Documents/aiwardrobe-pending-media/${ownerUuid}/${itemId}.jpg`
    );
    expect(uploadWardrobeImage).toHaveBeenCalledTimes(2);
    const versionedObjectId = (uploadWardrobeImage as jest.Mock).mock.calls[0][1];
    expect(versionedObjectId).toMatch(/^[0-9a-f-]{36}$/i);
    expect(versionedObjectId).not.toBe(itemId);
    expect((uploadWardrobeImage as jest.Mock).mock.calls[1][1]).toBe(versionedObjectId);

    const expectedOriginal = `https://storage.test/storage/v1/object/authenticated/wardrobe-images/${ownerUuid}/${versionedObjectId}/original.jpg`;
    const expectedThumbnail = `https://storage.test/storage/v1/object/authenticated/wardrobe-images/${ownerUuid}/${versionedObjectId}/thumbnail.jpg`;
    expect(mockUpdate).toHaveBeenCalledWith(
      expect.objectContaining({
        image_url: expectedOriginal,
        thumbnail_url: expectedThumbnail,
      })
    );
    expect(mockEq).toHaveBeenCalledWith('id', itemId);
    expect(mockEq).toHaveBeenCalledWith('user_id', ownerUuid);
    expect(removePendingWardrobeImage).toHaveBeenCalledTimes(2);
    expect(result).toEqual({
      id: itemId,
      imageUrl: expectedOriginal,
      thumbnailUrl: expectedThumbnail,
    });
  });

  test('cleans up staged pending media when DB update fails or account changes mid-upload', async () => {
    (uploadWardrobeImage as jest.Mock).mockImplementationOnce(async () => {
      authEvents.emitLogout();
      authEvents.emitLogin(otherUuid);
      return 'https://storage.test/stale.jpg';
    });
    await expect(saveClothingMediaUpdate(itemId, 'file:///cache/enhanced.jpg')).rejects.toThrow('Account changed');
    expect(mockUpdate).not.toHaveBeenCalled();
    expect(removePendingWardrobeImage).toHaveBeenCalledTimes(2);
  });

  test('rejects foreign-owner private wardrobe-images references before staging or uploading', async () => {
    const foreignUrl = `https://storage.test/storage/v1/object/authenticated/wardrobe-images/${otherUuid}/${itemId}/original.jpg`;
    await expect(saveClothingMediaUpdate(itemId, foreignUrl)).rejects.toMatchObject({ code: 'access_denied' });
    expect(stageNativeWardrobeImage).not.toHaveBeenCalled();
    expect(uploadWardrobeImage).not.toHaveBeenCalled();
    expect(mockUpdate).not.toHaveBeenCalled();
  });
});
