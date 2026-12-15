import React from 'react';
import { Alert } from 'react-native';
import { render, fireEvent, waitFor, act } from '@testing-library/react-native';
import { authEvents } from '../../store/authEvents';
import ClothingDetailEditor from '../../components/ClothingDetailEditor';
import ClothingDetailScreen from '../../screens/ClothingDetailScreen';
import { saveClothingEdits, saveClothingMediaUpdate } from '../../src/services/clothingEditorService';

const OWNER_ID = '11111111-1111-4111-8111-111111111111';
const OTHER_OWNER_ID = '22222222-2222-4222-8222-222222222222';
const CLOUD_IMAGE_URL = `https://test.supabase.co/storage/v1/object/authenticated/wardrobe-images/${OWNER_ID}/33333333-3333-4333-8333-333333333333/original.jpg`;
const ENHANCED_DATA_URL = 'data:image/jpeg;base64,RU5IQU5DRURfUEhPVE8=';

const mockAdd = jest.fn();
const mockUpdate = jest.fn();
const mockRemove = jest.fn();
const mockToggleFavorite = jest.fn();
const mockSyncToServer = jest.fn();
const mockGoBack = jest.fn();
const mockClassify = jest.fn();
const mockEnhance = jest.fn();
const mockGetInfoAsync = jest.fn();
const mockReadAsStringAsync = jest.fn();
const mockWriteAsStringAsync = jest.fn();
const mockDownloadAsync = jest.fn();
const mockDeleteAsync = jest.fn();
const mockManipulateAsync = jest.fn();

let mockRouteParams: Record<string, any> = {};
let mockStoreItems: any[] = [];
let mockPendingActions: any[] = [];

jest.mock('../../src/services/clothingEditorService', () => ({
  saveClothingEdits: jest.fn(),
  saveClothingMediaUpdate: jest.fn(),
}));

jest.mock('../../src/services/externalAIService', () => ({
  ExternalAIService: {
    classifyOnly: (...args: unknown[]) => mockClassify(...args),
    enhancePhoto: (...args: unknown[]) => mockEnhance(...args),
  },
}));

jest.mock('expo-file-system/legacy', () => ({
  cacheDirectory: 'file:///cache/',
  documentDirectory: 'file:///docs/',
  getInfoAsync: (...args: unknown[]) => mockGetInfoAsync(...args),
  readAsStringAsync: (...args: unknown[]) => mockReadAsStringAsync(...args),
  writeAsStringAsync: (...args: unknown[]) => mockWriteAsStringAsync(...args),
  downloadAsync: (...args: unknown[]) => mockDownloadAsync(...args),
  deleteAsync: (...args: unknown[]) => mockDeleteAsync(...args),
}));

jest.mock('expo-image-manipulator', () => ({
  SaveFormat: { JPEG: 'jpeg', PNG: 'png' },
  manipulateAsync: (...args: unknown[]) => mockManipulateAsync(...args),
}));

jest.mock('../../src/services/scanReviews', () => ({
  acknowledgeScanReviewItem: jest.fn().mockResolvedValue(undefined),
}));

jest.mock('../../store/wardrobeStore', () => ({
  __esModule: true,
  flushWardrobePersistence: jest.fn().mockResolvedValue(undefined),
  default: Object.assign(
    (selector: (state: any) => unknown) =>
      selector({
        items: mockStoreItems,
        pendingActions: mockPendingActions,
        syncToServer: mockSyncToServer,
        addItem: mockAdd,
        updateItem: mockUpdate,
        removeItem: mockRemove,
        toggleFavorite: mockToggleFavorite,
      }),
    {
      getState: () => ({
        items: mockStoreItems,
        pendingActions: mockPendingActions,
        syncToServer: mockSyncToServer,
        addItem: mockAdd,
        updateItem: mockUpdate,
        removeItem: mockRemove,
        toggleFavorite: mockToggleFavorite,
      }),
    }
  ),
}));

jest.mock('../../store/auth', () => ({
  __esModule: true,
  default: Object.assign(
    (selector: (state: any) => unknown) =>
      selector({
        user: { id: OWNER_ID },
        session: { user: { id: OWNER_ID }, access_token: 'owner-token' },
      }),
    {
      getState: () => ({
        user: { id: OWNER_ID },
        session: { user: { id: OWNER_ID }, access_token: 'owner-token' },
      }),
    }
  ),
}));

jest.mock('@react-navigation/native', () => ({
  useNavigation: () => ({ goBack: mockGoBack, canGoBack: () => true, navigate: jest.fn() }),
  useRoute: () => ({ params: mockRouteParams }),
}));

jest.mock('react-i18next', () => ({
  useTranslation: () => ({ t: (key: string) => key }),
}));

jest.mock('expo-haptics', () => ({
  selectionAsync: jest.fn(),
  impactAsync: jest.fn(),
  notificationAsync: jest.fn(),
  ImpactFeedbackStyle: { Light: 'light' },
  NotificationFeedbackType: { Success: 'success', Error: 'error' },
}));

jest.mock('../../components/ui/ScaledText', () => ({
  ScaledText: require('react-native').Text,
}));

beforeEach(() => {
  jest.clearAllMocks();
  authEvents.emitLogin(OWNER_ID);
  mockRouteParams = {};
  mockStoreItems = [];
  mockPendingActions = [];
  mockAdd.mockResolvedValue(undefined);
  mockSyncToServer.mockResolvedValue(undefined);
  mockGetInfoAsync.mockResolvedValue({ exists: true, isDirectory: false, size: 1_200_000 });
  mockReadAsStringAsync.mockResolvedValue('FULL_RES_BASE64');
  mockWriteAsStringAsync.mockResolvedValue(undefined);
  mockDownloadAsync.mockImplementation(async (_url: string, dest: string) => ({ uri: dest, status: 200 }));
  mockDeleteAsync.mockResolvedValue(undefined);
  mockManipulateAsync.mockResolvedValue({
    uri: 'file:///cache/preview-768.jpg',
    width: 768,
    height: 1024,
    base64: 'PREVIEW_768_BASE64',
  });
  (saveClothingEdits as jest.Mock).mockResolvedValue({ id: 'existing-1' });
  (saveClothingMediaUpdate as jest.Mock).mockResolvedValue({
    id: 'existing-1',
    imageUrl: `https://test.supabase.co/storage/v1/object/authenticated/wardrobe-images/${OWNER_ID}/new-version/original.jpg`,
    thumbnailUrl: `https://test.supabase.co/storage/v1/object/authenticated/wardrobe-images/${OWNER_ID}/new-version/thumbnail.jpg`,
  });
});

describe('ClothingDetailEditor background classification and Enhance Photo UX', () => {
  test('opens immediately, keeps Save and Enhance enabled during classification, and preserves manual user selections', async () => {
    mockRouteParams = { imageUri: 'file:///full-res-camera.jpg' };
    let resolveClassify!: (value: any) => void;
    mockClassify.mockReturnValueOnce(new Promise(resolve => { resolveClassify = resolve; }));

    const alertSpy = jest.spyOn(Alert, 'alert').mockImplementation(() => undefined);
    try {
      const view = render(<ClothingDetailEditor />);

      await waitFor(() => expect(mockClassify).toHaveBeenCalledWith('PREVIEW_768_BASE64'));
      expect(mockManipulateAsync).toHaveBeenCalledWith(
        'file:///full-res-camera.jpg',
        [{ resize: { width: 768 } }],
        { compress: 0.75, format: 'jpeg', base64: true }
      );

      // Subtle non-blocking badge shown; Save & Enhance are both immediately usable
      expect(view.getByTestId('clothingEditorAnalyzingBadge')).toBeTruthy();
      expect(view.getByText('clothingEditor.detectingDetails')).toBeTruthy();
      expect(view.getByTestId('clothingEditorSave').props.accessibilityState).toMatchObject({ disabled: false, busy: false });
      expect(view.getByTestId('clothingEditorEnhanceButton').props.accessibilityState).toMatchObject({ disabled: false });

      // User manually picks "bottoms" and "black" before classification finishes
      fireEvent.press(view.getByText('clothingEditor.types.bottoms'));
      fireEvent.press(view.getByLabelText('clothingEditor.colors.black'));

      // Background classification completes with outerwear + beige + wool (winter)
      await act(async () => {
        resolveClassify({
          success: true,
          description: 'Beige wool coat',
          classification: {
            category: 'coat',
            section: 'outerwear',
            confidence: 0.94,
            attributes: { color: 'beige', material: 'wool', style: 'formal' },
          },
        });
      });

      await waitFor(() => expect(view.queryByTestId('clothingEditorAnalyzingBadge')).toBeNull());

      // Save uses user's touched type ('bottoms') & color ('black'), AI-filled untouched season ('winter'), and full-res original URI
      fireEvent.press(view.getByTestId('clothingEditorSave'));
      await waitFor(() => expect(mockAdd).toHaveBeenCalledWith(expect.objectContaining({
        imageUrl: 'file:///full-res-camera.jpg',
        category: 'bottoms',
        primaryColor: 'black',
        seasons: ['winter'],
      })));
    } finally {
      alertSpy.mockRestore();
    }
  });

  test('Enhance Photo calls ExternalAIService.enhancePhoto, toggles Original/Enhanced, and saves active choice', async () => {
    mockRouteParams = { imageUri: 'file:///full-res-shirt.jpg', detectedType: 'tops', detectedColor: 'white' };
    let resolveEnhance!: (value: any) => void;
    mockEnhance.mockReturnValueOnce(new Promise(resolve => { resolveEnhance = resolve; }));

    const alertSpy = jest.spyOn(Alert, 'alert').mockImplementation(() => undefined);
    try {
      const view = render(<ClothingDetailEditor />);

      fireEvent.press(view.getByTestId('clothingEditorEnhanceButton'));
      await waitFor(() => expect(view.getByText('clothingEditor.enhancingPhoto')).toBeTruthy());
      expect(mockReadAsStringAsync).toHaveBeenCalledWith('file:///full-res-shirt.jpg', { encoding: 'base64' });
      expect(mockEnhance).toHaveBeenCalledWith('FULL_RES_BASE64', { dewrinkle: true, backgroundHex: '#FFFFFF' });

      await act(async () => {
        resolveEnhance({
          success: true,
          enhancedImageDataUrl: ENHANCED_DATA_URL,
          mimeType: 'image/jpeg',
          provider: 'gemini',
          dewrinkled: true,
          backgroundHex: '#FFFFFF',
        });
      });

      await waitFor(() => expect(view.getByTestId('clothingEditorMediaToggle')).toBeTruthy());
      expect(view.getByTestId('clothingEditorUseEnhanced').props.accessibilityState).toMatchObject({ selected: true });
      expect(mockWriteAsStringAsync).toHaveBeenCalledWith(
        expect.stringMatching(/^file:\/\/\/cache\/enhanced-.*\.jpg$/),
        'RU5IQU5DRURfUEhPVE8=',
        { encoding: 'base64' }
      );
      const writtenUri = mockWriteAsStringAsync.mock.calls[0][0];

      // Toggle back to Original — saving should keep the untouched original photo
      fireEvent.press(view.getByTestId('clothingEditorUseOriginal'));
      expect(view.getByTestId('clothingEditorUseOriginal').props.accessibilityState).toMatchObject({ selected: true });
      fireEvent.press(view.getByTestId('clothingEditorSave'));
      await waitFor(() => expect(mockAdd).toHaveBeenCalledWith(expect.objectContaining({
        imageUrl: 'file:///full-res-shirt.jpg',
      })));

      // Toggle back to Enhanced — saving uses the enhanced photo URI
      mockAdd.mockClear();
      fireEvent.press(view.getByTestId('clothingEditorUseEnhanced'));
      fireEvent.press(view.getByTestId('clothingEditorSave'));
      await waitFor(() => expect(mockAdd).toHaveBeenCalledWith(expect.objectContaining({
        imageUrl: writtenUri,
      })));
    } finally {
      alertSpy.mockRestore();
    }
  });

  test('Enhance Photo error preserves original photo and displays inline error message', async () => {
    mockRouteParams = { imageUri: 'file:///full-res-shirt.jpg', detectedType: 'tops' };
    mockEnhance.mockResolvedValueOnce({ success: false, error: 'enhance_unavailable', failureKind: 'provider' });

    const view = render(<ClothingDetailEditor />);
    fireEvent.press(view.getByTestId('clothingEditorEnhanceButton'));

    await waitFor(() => expect(view.getByTestId('clothingEditorEnhanceError')).toBeTruthy());
    expect(view.getByText('clothingEditor.enhanceFailed')).toBeTruthy();
    expect(view.queryByTestId('clothingEditorMediaToggle')).toBeNull();
  });

  test('account switch during Enhance Photo drops late enhanced result', async () => {
    mockRouteParams = { imageUri: 'file:///full-res-shirt.jpg', detectedType: 'tops' };
    let resolveEnhance!: (value: any) => void;
    mockEnhance.mockReturnValueOnce(new Promise(resolve => { resolveEnhance = resolve; }));

    const view = render(<ClothingDetailEditor />);
    fireEvent.press(view.getByTestId('clothingEditorEnhanceButton'));
    await waitFor(() => expect(mockEnhance).toHaveBeenCalledTimes(1));

    act(() => {
      authEvents.emitLogout();
      authEvents.emitLogin(OTHER_OWNER_ID);
    });

    await act(async () => {
      resolveEnhance({ success: true, enhancedImageDataUrl: ENHANCED_DATA_URL, mimeType: 'image/jpeg' });
    });

    expect(view.queryByTestId('clothingEditorMediaToggle')).toBeNull();
  });

  test('editing an existing item with cloud URL downloads with auth header and saves enhanced media via saveClothingMediaUpdate', async () => {
    mockRouteParams = {
      existingItem: {
        id: 'existing-1',
        userId: OWNER_ID,
        imageUrl: CLOUD_IMAGE_URL,
        category: 'top',
        subCategory: 'tops',
        primaryColor: 'white',
        colorHex: '#FFFFFF',
        seasons: ['summer'],
        occasions: ['casual'],
        wearCount: 0,
        lastWornAt: null,
        isFavorite: false,
        pattern: '',
        material: '',
        createdAt: '2026-01-01',
        updatedAt: '2026-01-01',
      },
    };
    mockEnhance.mockResolvedValueOnce({
      success: true,
      enhancedImageDataUrl: ENHANCED_DATA_URL,
      mimeType: 'image/jpeg',
    });

    const alertSpy = jest.spyOn(Alert, 'alert').mockImplementation(() => undefined);
    try {
      const view = render(<ClothingDetailEditor />);
      fireEvent.press(view.getByTestId('clothingEditorEnhanceButton'));

      await waitFor(() => expect(view.getByTestId('clothingEditorMediaToggle')).toBeTruthy());
      expect(mockDownloadAsync).toHaveBeenCalledWith(
        CLOUD_IMAGE_URL,
        expect.stringMatching(/^file:\/\/\/cache\/enhance-src-.*\.jpg$/),
        { headers: { Authorization: 'Bearer owner-token' } }
      );
      const enhancedLocalUri = mockWriteAsStringAsync.mock.calls[0][0];

      fireEvent.press(view.getByTestId('clothingEditorSave'));
      await waitFor(() => expect(saveClothingMediaUpdate).toHaveBeenCalledWith('existing-1', enhancedLocalUri));
      expect(saveClothingEdits).toHaveBeenCalledWith('existing-1', expect.any(Object));
      expect(mockUpdate).toHaveBeenLastCalledWith(
        'existing-1',
        expect.objectContaining({
          imageUrl: `https://test.supabase.co/storage/v1/object/authenticated/wardrobe-images/${OWNER_ID}/new-version/original.jpg`,
          thumbnailUrl: `https://test.supabase.co/storage/v1/object/authenticated/wardrobe-images/${OWNER_ID}/new-version/thumbnail.jpg`,
        })
      );
      expect(mockUpdate).toHaveBeenCalledTimes(1);
    } finally {
      alertSpy.mockRestore();
    }
  });

  test('normalizes HEIC camera photos for Enhance Photo without mutating originalImageUri', async () => {
    mockRouteParams = { imageUri: 'file:///camera/IMG_9001.heic', detectedType: 'tops', detectedColor: 'white' };
    mockManipulateAsync.mockResolvedValueOnce({
      uri: 'file:///cache/heic-normalized.jpg',
      width: 3024,
      height: 4032,
      base64: 'NORMALIZED_HEIC_JPEG_BASE64',
    });
    mockEnhance.mockResolvedValueOnce({
      success: true,
      enhancedImageDataUrl: ENHANCED_DATA_URL,
      mimeType: 'image/jpeg',
    });

    const alertSpy = jest.spyOn(Alert, 'alert').mockImplementation(() => undefined);
    try {
      const view = render(<ClothingDetailEditor />);

      fireEvent.press(view.getByTestId('clothingEditorEnhanceButton'));
      await waitFor(() => expect(view.getByTestId('clothingEditorMediaToggle')).toBeTruthy());

      expect(mockManipulateAsync).toHaveBeenCalledWith(
        'file:///camera/IMG_9001.heic',
        [],
        { compress: 0.96, format: 'jpeg', base64: true }
      );
      expect(mockEnhance).toHaveBeenCalledWith('NORMALIZED_HEIC_JPEG_BASE64', {
        dewrinkle: true,
        backgroundHex: '#FFFFFF',
      });
      expect(mockDeleteAsync).toHaveBeenCalledWith('file:///cache/heic-normalized.jpg', {
        idempotent: true,
      });

      // Switching back to Original still saves the untouched original HEIC URI
      fireEvent.press(view.getByTestId('clothingEditorUseOriginal'));
      fireEvent.press(view.getByTestId('clothingEditorSave'));
      await waitFor(() =>
        expect(mockAdd).toHaveBeenCalledWith(
          expect.objectContaining({ imageUrl: 'file:///camera/IMG_9001.heic' })
        )
      );
    } finally {
      alertSpy.mockRestore();
    }
  });

  test('existing-item save flushes unsynced add_item first and awaits BOTH saveClothingEdits and saveClothingMediaUpdate before mutating store', async () => {
    mockPendingActions = [{ id: 'pending-1', type: 'add_item', payload: { id: 'existing-1' } }];
    mockRouteParams = {
      existingItem: {
        id: 'existing-1',
        userId: OWNER_ID,
        imageUrl: CLOUD_IMAGE_URL,
        category: 'top',
        subCategory: 'tops',
        primaryColor: 'white',
        colorHex: '#FFFFFF',
        seasons: ['summer'],
        occasions: ['casual'],
        wearCount: 0,
        lastWornAt: null,
        isFavorite: false,
        pattern: '',
        material: '',
        createdAt: '2026-01-01',
        updatedAt: '2026-01-01',
      },
    };
    mockEnhance.mockResolvedValueOnce({
      success: true,
      enhancedImageDataUrl: ENHANCED_DATA_URL,
      mimeType: 'image/jpeg',
    });

    let resolveMediaUpdate!: (value: any) => void;
    (saveClothingMediaUpdate as jest.Mock).mockReturnValueOnce(
      new Promise(resolve => {
        resolveMediaUpdate = resolve;
      })
    );

    const alertSpy = jest.spyOn(Alert, 'alert').mockImplementation(() => undefined);
    try {
      const view = render(<ClothingDetailEditor />);
      fireEvent.press(view.getByTestId('clothingEditorEnhanceButton'));
      await waitFor(() => expect(view.getByTestId('clothingEditorMediaToggle')).toBeTruthy());

      fireEvent.press(view.getByTestId('clothingEditorSave'));
      await waitFor(() => expect(saveClothingMediaUpdate).toHaveBeenCalledTimes(1));

      // Pending add_item synced before remote edits, and store is NOT mutated while media upload is in-flight
      expect(mockSyncToServer).toHaveBeenCalledTimes(1);
      expect(mockSyncToServer.mock.invocationCallOrder[0]).toBeLessThan(
        (saveClothingEdits as jest.Mock).mock.invocationCallOrder[0]
      );
      expect((saveClothingEdits as jest.Mock).mock.invocationCallOrder[0]).toBeLessThan(
        (saveClothingMediaUpdate as jest.Mock).mock.invocationCallOrder[0]
      );
      expect(mockUpdate).not.toHaveBeenCalled();

      await act(async () => {
        resolveMediaUpdate({
          id: 'existing-1',
          imageUrl: `https://test.supabase.co/storage/v1/object/authenticated/wardrobe-images/${OWNER_ID}/v2/original.jpg`,
          thumbnailUrl: `https://test.supabase.co/storage/v1/object/authenticated/wardrobe-images/${OWNER_ID}/v2/thumbnail.jpg`,
        });
      });

      expect(mockUpdate).toHaveBeenCalledTimes(1);
      expect((saveClothingMediaUpdate as jest.Mock).mock.invocationCallOrder[0]).toBeLessThan(
        mockUpdate.mock.invocationCallOrder[0]
      );
    } finally {
      alertSpy.mockRestore();
    }
  });

  test('existing-item save leaves local store untouched if saveClothingMediaUpdate fails after saveClothingEdits', async () => {
    mockRouteParams = {
      existingItem: {
        id: 'existing-1',
        userId: OWNER_ID,
        imageUrl: CLOUD_IMAGE_URL,
        category: 'top',
        subCategory: 'tops',
        primaryColor: 'white',
        colorHex: '#FFFFFF',
        seasons: ['summer'],
        occasions: ['casual'],
        wearCount: 0,
        lastWornAt: null,
        isFavorite: false,
        pattern: '',
        material: '',
        createdAt: '2026-01-01',
        updatedAt: '2026-01-01',
      },
    };
    mockEnhance.mockResolvedValueOnce({
      success: true,
      enhancedImageDataUrl: ENHANCED_DATA_URL,
      mimeType: 'image/jpeg',
    });
    (saveClothingMediaUpdate as jest.Mock).mockRejectedValueOnce(new Error('storage upload failed'));

    const alertSpy = jest.spyOn(Alert, 'alert').mockImplementation(() => undefined);
    const errorSpy = jest.spyOn(console, 'error').mockImplementation(() => undefined);
    try {
      const view = render(<ClothingDetailEditor />);
      fireEvent.press(view.getByTestId('clothingEditorEnhanceButton'));
      await waitFor(() => expect(view.getByTestId('clothingEditorMediaToggle')).toBeTruthy());

      fireEvent.press(view.getByTestId('clothingEditorSave'));
      await waitFor(() =>
        expect(alertSpy).toHaveBeenCalledWith('clothingEditor.error', 'clothingEditor.failedToSaveItem')
      );
      expect(mockUpdate).not.toHaveBeenCalled();
    } finally {
      alertSpy.mockRestore();
      errorSpy.mockRestore();
    }
  });
});

describe('ClothingDetailScreen Enhance Photo UX and persistence', () => {
  const savedItem = {
    id: 'existing-1',
    userId: OWNER_ID,
    name: 'Linen Shirt',
    category: 'top',
    subCategory: 't-shirt',
    primaryColor: 'White',
    colorHex: '#FFFFFF',
    seasons: ['summer'],
    occasions: ['casual'],
    wearCount: 2,
    lastWornAt: null,
    isFavorite: false,
    pattern: '',
    material: 'linen',
    imageUrl: CLOUD_IMAGE_URL,
    createdAt: '2026-01-01',
    updatedAt: '2026-01-01',
  };

  test('enhances saved item photo in view mode, toggles Original/Enhanced, and persists via saveClothingMediaUpdate', async () => {
    mockRouteParams = { itemId: 'existing-1' };
    mockStoreItems = [savedItem];
    mockEnhance.mockResolvedValueOnce({
      success: true,
      enhancedImageDataUrl: ENHANCED_DATA_URL,
      mimeType: 'image/jpeg',
    });

    const alertSpy = jest.spyOn(Alert, 'alert').mockImplementation(() => undefined);
    try {
      const view = render(<ClothingDetailScreen />);

      fireEvent.press(view.getByTestId('clothingDetailEnhanceButton'));
      await waitFor(() => expect(view.getByTestId('clothingDetailMediaToggle')).toBeTruthy());

      expect(mockDownloadAsync).toHaveBeenCalledWith(
        CLOUD_IMAGE_URL,
        expect.stringMatching(/^file:\/\/\/cache\/detail-enhance-src-.*\.jpg$/),
        { headers: { Authorization: 'Bearer owner-token' } }
      );
      expect(mockEnhance).toHaveBeenCalledWith('FULL_RES_BASE64', { dewrinkle: true, backgroundHex: '#FFFFFF' });

      // Toggling to Original disables Save Enhanced Photo
      fireEvent.press(view.getByTestId('clothingDetailUseOriginal'));
      expect(view.getByTestId('clothingDetailSaveEnhanced').props.accessibilityState).toMatchObject({ disabled: true });

      // Toggling back to Enhanced re-enables Save Enhanced Photo and persists
      fireEvent.press(view.getByTestId('clothingDetailUseEnhanced'));
      expect(view.getByTestId('clothingDetailSaveEnhanced').props.accessibilityState).toMatchObject({ disabled: false });

      fireEvent.press(view.getByTestId('clothingDetailSaveEnhanced'));
      const enhancedLocalUri = mockWriteAsStringAsync.mock.calls[0][0];
      await waitFor(() => expect(saveClothingMediaUpdate).toHaveBeenCalledWith('existing-1', enhancedLocalUri));
      expect(mockUpdate).toHaveBeenCalledWith('existing-1', {
        imageUrl: `https://test.supabase.co/storage/v1/object/authenticated/wardrobe-images/${OWNER_ID}/new-version/original.jpg`,
        thumbnailUrl: `https://test.supabase.co/storage/v1/object/authenticated/wardrobe-images/${OWNER_ID}/new-version/thumbnail.jpg`,
      });
      expect(alertSpy).toHaveBeenCalledWith('clothingEditor.saved', 'clothingEditor.enhancedPhotoSaved');
    } finally {
      alertSpy.mockRestore();
    }
  });

  test('account change during saveClothingMediaUpdate prevents updating the next account store', async () => {
    mockRouteParams = { itemId: 'existing-1' };
    mockStoreItems = [savedItem];
    mockEnhance.mockResolvedValueOnce({
      success: true,
      enhancedImageDataUrl: ENHANCED_DATA_URL,
      mimeType: 'image/jpeg',
    });
    let resolveMediaSave!: (value: any) => void;
    (saveClothingMediaUpdate as jest.Mock).mockReturnValueOnce(new Promise(resolve => { resolveMediaSave = resolve; }));

    const view = render(<ClothingDetailScreen />);
    fireEvent.press(view.getByTestId('clothingDetailEnhanceButton'));
    await waitFor(() => expect(view.getByTestId('clothingDetailSaveEnhanced')).toBeTruthy());

    fireEvent.press(view.getByTestId('clothingDetailSaveEnhanced'));
    act(() => {
      authEvents.emitLogout();
      authEvents.emitLogin(OTHER_OWNER_ID);
    });

    await act(async () => {
      resolveMediaSave({
        id: 'existing-1',
        imageUrl: 'https://test.supabase.co/storage/v1/object/authenticated/wardrobe-images/new/original.jpg',
        thumbnailUrl: 'https://test.supabase.co/storage/v1/object/authenticated/wardrobe-images/new/thumbnail.jpg',
      });
    });

    expect(mockUpdate).not.toHaveBeenCalled();
  });

  test('enhancement failure on detail screen shows inline error and keeps original photo', async () => {
    mockRouteParams = { itemId: 'existing-1' };
    mockStoreItems = [savedItem];
    mockEnhance.mockRejectedValueOnce(new Error('network down'));

    const view = render(<ClothingDetailScreen />);
    fireEvent.press(view.getByTestId('clothingDetailEnhanceButton'));

    await waitFor(() => expect(view.getByTestId('clothingDetailEnhanceError')).toBeTruthy());
    expect(view.getByText('clothingEditor.enhanceFailed')).toBeTruthy();
    expect(saveClothingMediaUpdate).not.toHaveBeenCalled();
  });

  test('detail screen flushes pending add_item via syncToServer before saveClothingMediaUpdate', async () => {
    mockRouteParams = { itemId: 'existing-1' };
    mockStoreItems = [savedItem];
    mockPendingActions = [{ id: 'pending-create-1', type: 'add_item', payload: { id: 'existing-1' } }];
    mockEnhance.mockResolvedValueOnce({
      success: true,
      enhancedImageDataUrl: ENHANCED_DATA_URL,
      mimeType: 'image/jpeg',
    });

    const alertSpy = jest.spyOn(Alert, 'alert').mockImplementation(() => undefined);
    try {
      const view = render(<ClothingDetailScreen />);
      fireEvent.press(view.getByTestId('clothingDetailEnhanceButton'));
      await waitFor(() => expect(view.getByTestId('clothingDetailSaveEnhanced')).toBeTruthy());

      fireEvent.press(view.getByTestId('clothingDetailSaveEnhanced'));
      await waitFor(() => expect(saveClothingMediaUpdate).toHaveBeenCalledTimes(1));

      expect(mockSyncToServer).toHaveBeenCalledTimes(1);
      expect(mockSyncToServer.mock.invocationCallOrder[0]).toBeLessThan(
        (saveClothingMediaUpdate as jest.Mock).mock.invocationCallOrder[0]
      );
      expect(mockUpdate).toHaveBeenCalledTimes(1);
    } finally {
      alertSpy.mockRestore();
    }
  });
});

describe('Enhance Photo i18n locale parity', () => {
  const requiredKeys = [
    'detectingDetails',
    'enhancePhoto',
    'enhancingPhoto',
    'enhanceDescription',
    'useOriginal',
    'useEnhanced',
    'enhanceFailed',
    'saveEnhancedPhoto',
    'enhancedPhotoSaved',
    'discardEnhanced',
  ];

  test.each(['en', 'ru', 'uz'])('%s locale defines all Enhance Photo and background classification keys', locale => {
    const messages = require(`../../i18n/locales/${locale}.json`);
    for (const key of requiredKeys) {
      expect(typeof messages.clothingEditor?.[key]).toBe('string');
      expect(messages.clothingEditor[key].trim().length).toBeGreaterThan(0);
    }
  });
});
