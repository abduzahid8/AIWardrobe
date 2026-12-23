import React from 'react';
import { render, fireEvent, waitFor, act } from '@testing-library/react-native';
import { NavigationContext } from '@react-navigation/native';
import AsyncStorage from '@react-native-async-storage/async-storage';
import * as ImagePicker from 'expo-image-picker';

import MannequinTryOnScreen from '../../screens/MannequinTryOnScreen';
import BodyProfileScreen from '../../screens/BodyProfileScreen';
import OutfitResultsView from '../../features/outfit-generator/components/OutfitResultsView';
import useBodyProfileStore, {
  selectActiveMannequinSpec,
  selectActiveProfile,
} from '../../store/bodyProfileStore';
import {
  MannequinServiceError,
  renderMultiGarmentOutfit,
} from '../../src/services/mannequinService';
import { manualSpec, adjustFit } from '../../src/services/mannequinFit';
import { Alert } from 'react-native';

const mockNavigate = jest.fn();
const mockGoBack = jest.fn();
let mockRouteParams: Record<string, unknown> | undefined = {};
const mockRequireFeature = jest.fn((_feature?: string) => true);

jest.mock('../../src/config/env', () => {
  const Config = {
    supabase: { url: 'https://test.supabase.co', anonKey: 'test-key' },
    api: { url: 'http://localhost:3000', tryonWorkerUrl: 'https://worker.test' },
  };
  return { __esModule: true, Config, default: Config };
});
jest.mock('@react-navigation/native', () => {
  const actual = jest.requireActual('@react-navigation/native');
  return {
    ...actual,
    useRoute: () => ({ params: mockRouteParams }),
    useNavigation: () => ({ navigate: mockNavigate, goBack: mockGoBack, canGoBack: () => true }),
  };
});

jest.mock('../../hooks/useAppNavigation', () => ({
  useAppNavigation: () => ({ navigate: mockNavigate, goBack: mockGoBack, canGoBack: () => true }),
}));

jest.mock('react-i18next', () => {
  const enLocale = require('../../i18n/locales/en.json') as Record<string, unknown>;
  const lookup = (pathKey: string): string | undefined => {
    const parts = pathKey.split('.');
    let cur: unknown = enLocale;
    for (const part of parts) {
      if (cur && typeof cur === 'object' && part in (cur as Record<string, unknown>)) {
        cur = (cur as Record<string, unknown>)[part];
      } else {
        return undefined;
      }
    }
    return typeof cur === 'string' ? cur : undefined;
  };
  return {
    useTranslation: () => ({
      t: (key: string, opts?: string | { defaultValue?: string; returnObjects?: boolean; [k: string]: unknown }) => {
        if (typeof opts === 'string') return lookup(key) || opts;
        if (opts?.returnObjects) {
          const parts = key.split('.');
          let cur: unknown = enLocale;
          for (const part of parts) {
            cur = cur && typeof cur === 'object' ? (cur as Record<string, unknown>)[part] : undefined;
          }
          if (Array.isArray(cur)) return cur;
        }
        let text = lookup(key) || opts?.defaultValue || key;
        if (opts && typeof opts === 'object') {
          for (const [k, v] of Object.entries(opts)) {
            if (k !== 'defaultValue' && k !== 'returnObjects') {
              text = text.replace(new RegExp(`\\{\\{${k}\\}\\}`, 'g'), String(v));
            }
          }
        }
        return text;
      },
    }),
  };
});

jest.mock('expo-image-picker', () => ({
  requestMediaLibraryPermissionsAsync: jest.fn().mockResolvedValue({ status: 'granted' }),
  requestCameraPermissionsAsync: jest.fn().mockResolvedValue({ status: 'granted' }),
  launchImageLibraryAsync: jest.fn(),
  launchCameraAsync: jest.fn(),
}));

jest.mock('expo-media-library', () => ({
  requestPermissionsAsync: jest.fn().mockResolvedValue({ granted: true }),
  saveToLibraryAsync: jest.fn().mockResolvedValue(undefined),
}));

jest.mock('expo-haptics', () => ({
  notificationAsync: jest.fn().mockResolvedValue(undefined),
  NotificationFeedbackType: { Success: 'success' },
}));

jest.mock('expo-file-system/legacy', () => ({
  cacheDirectory: 'file:///tmp/',
  downloadAsync: jest.fn().mockResolvedValue({ uri: 'file:///tmp/look.webp' }),
  deleteAsync: jest.fn().mockResolvedValue(undefined),
}));

jest.mock('@react-native-async-storage/async-storage', () => {
  const store = new Map<string, string>();
  return {
    __esModule: true,
    default: {
      getItem: jest.fn(async (k: string) => store.get(k) ?? null),
      setItem: jest.fn(async (k: string, v: string) => {
        store.set(k, v);
      }),
      clear: jest.fn(async () => {
        store.clear();
      }),
    },
  };
});

jest.mock('../../src/hooks/useSubscriptionGate', () => ({
  useSubscriptionGate: () => ({
    requireFeature: mockRequireFeature,
    canAccess: () => true,
    getRemaining: () => -1,
    getDailyLimit: () => -1,
    tier: 'premium',
  }),
}));

jest.mock('../../store/auth', () => ({
  __esModule: true,
  default: jest.requireActual('zustand').create(() => ({
    user: { id: 'user-mannequin-1' },
    session: { user: { id: 'user-mannequin-1' }, access_token: 'test-token' },
  })),
}));

jest.mock('../../store/wardrobeStore', () => ({
  __esModule: true,
  default: (selector: (s: { items: unknown[] }) => unknown) =>
    selector({
      items: [
        {
          id: 'w-top-1',
          name: 'Linen Camp Shirt',
          category: 'top',
          subCategory: 'shirt',
          imageUrl:
            'https://test.supabase.co/storage/v1/object/authenticated/wardrobe-images/11111111-1111-1111-1111-111111111111/linen-shirt.png',
          thumbnailUrl:
            'https://test.supabase.co/storage/v1/object/authenticated/wardrobe-images/11111111-1111-1111-1111-111111111111/linen-shirt.png',
        },
        {
          id: 'w-bottom-1',
          name: 'Pleated Chinos',
          category: 'bottom',
          subCategory: 'trousers',
          imageUrl:
            'https://test.supabase.co/storage/v1/object/authenticated/wardrobe-images/11111111-1111-1111-1111-111111111111/chinos.png',
          thumbnailUrl:
            'https://test.supabase.co/storage/v1/object/authenticated/wardrobe-images/11111111-1111-1111-1111-111111111111/chinos.png',
        },
      ],
    }),
}));

jest.mock('../../store/shopCatalogStore', () => ({
  __esModule: true,
  default: (selector: (s: { items: unknown[] }) => unknown) =>
    selector({
      items: [
        {
          id: 's-layer-1',
          name: 'Wool Blazer',
          brand: 'Studio',
          price: 220,
          currency: 'USD',
          imageUrl: 'https://cdn.example.com/blazer.png',
          garmentType: 'upper_body',
          category: 'outerwear',
        },
      ],
    }),
}));

jest.mock('../../src/services/mannequinService', () => {
  const actual = jest.requireActual('../../src/services/mannequinService');
  return {
    ...actual,
    resolveMannequin: jest.fn(async (id: string) => actual.viewUrls(id)),
    renderMultiGarmentOutfit: jest.fn(),
  };
});

jest.mock('../../components/ui/ScaledText', () => {
  const { Text } = jest.requireActual('react-native');
  return { ScaledText: Text };
});

jest.mock('react-native-safe-area-context', () => {
  const { View } = jest.requireActual('react-native');
  return { SafeAreaView: View };
});

const mockedRender = renderMultiGarmentOutfit as jest.Mock;

jest.mock('../../src/components/MediaImage', () => ({
  Image: jest.requireActual('react-native').Image,
  ExpoImage: jest.requireActual('react-native').Image,
}));
jest.mock('../../src/services/mannequinProfile', () => ({
  ...jest.requireActual('../../src/services/mannequinProfile'),
  restoreMannequin: jest.fn(async () => undefined),
  syncProfile: jest.fn(async () => 'synced'),
}));

beforeEach(async () => {
  jest.clearAllMocks();
  mockRouteParams = undefined;
  mockRequireFeature.mockReturnValue(true);
  useBodyProfileStore.getState().reset();
  await AsyncStorage.clear();
});

describe('MannequinTryOnScreen', () => {
  const verifiedBase =
    'https://test.supabase.co/storage/v1/object/authenticated/wardrobe-images/11111111-1111-1111-1111-111111111111';
  const initialItems = [
    { id: 'w-top-1', name: 'White Oxford shirt', image: `${verifiedBase}/tee.png`, type: 'top' },
    { id: 'w-jacket', name: 'Jacket', imageUrl: `${verifiedBase}/layer.png`, macroCategory: 'outerwear' },
    { id: 'w-bottom-1', name: 'Pant', imageUrl: `${verifiedBase}/pants.png`, garmentType: 'lower_body' },
    { id: 'shoe', name: 'Loafer', imageUrl: `${verifiedBase}/s.png`, garmentType: 'shoes' },
  ];

  it('keeps all 4 verified slots (bottom, top, layer, shoes), allows slot swap via picker sheet, and removes legacy controls', async () => {
    mockRouteParams = { initialItems, sourceScreen: 'AIOutfit' };
    const ui = render(<MannequinTryOnScreen />);
    await ui.findByTestId('mannequinBare');

    expect(ui.getByTestId('outfitSlot-layer')).toBeTruthy();
    expect(ui.getByTestId('outfitSlot-top')).toBeTruthy();
    expect(ui.getByTestId('outfitSlot-bottom')).toBeTruthy();
    expect(ui.getByTestId('outfitSlot-shoes')).toBeTruthy();

    expect(ui.queryByTestId('modePersonalBtn')).toBeNull();
    expect(ui.queryByTestId('quickModel-female')).toBeNull();
    expect(ui.queryByTestId('singleMode')).toBeNull();
    expect(ui.queryByTestId('multiMode')).toBeNull();
    expect(ui.queryByTestId('shopRightsBanner')).toBeNull();

    // Tap shoes slot -> opens slot picker sheet -> pick white sneakers
    fireEvent.press(ui.getByTestId('outfitSlot-shoes'));
    expect(ui.getByTestId('slotPickerModal')).toBeTruthy();
    fireEvent.press(ui.getByTestId('sourceStudioTab'));
    fireEvent.press(ui.getByTestId('mannequinPickGarment-basic_white_sneakers'));

    // Clear layer slot
    fireEvent.press(ui.getByTestId('clearSlot-layer'));
    fireEvent.press(ui.getByTestId('mannequinRenderCompositeBtn'));
    await ui.findByTestId('consentAgreeBtn');
    fireEvent.press(ui.getByTestId('consentAgreeBtn'));

    await waitFor(() => expect(mockedRender).toHaveBeenCalled());
    expect(mockedRender.mock.calls[0][0].garments.map((g: { id: string; slot: string }) => [g.slot, g.id])).toEqual([
      ['bottom', 'w-bottom-1'],
      ['top', 'w-top-1'],
      ['shoes', 'basic_white_sneakers'],
    ]);
  });

  it('keeps invalid/non-HTTPS URLs (e.g. http://localhost/bad.jpg) in unverifiedBySlot, never sends them to renderMultiGarmentOutfit, and offers 1-tap Match', async () => {
    mockRouteParams = {
      initialItems: [
        { id: 'bad-1', name: 'Bad Local Coat', imageUrl: 'http://localhost/bad.jpg', category: 'outerwear' },
      ],
      sourceScreen: 'HomeScreen',
    };
    const ui = render(<MannequinTryOnScreen />);
    await ui.findByTestId('mannequinBare');
    expect(ui.queryByTestId('shopRightsBanner')).toBeNull();
    expect(ui.getByText('Swap')).toBeTruthy();
    expect(ui.getByTestId('matchUnverifiedBtn')).toBeTruthy();
    expect(mockedRender).not.toHaveBeenCalled();

    fireEvent.press(ui.getByTestId('matchUnverifiedBtn'));
    expect(ui.queryByTestId('matchUnverifiedBtn')).toBeNull();
    expect(ui.getByTestId('clearSlot-layer')).toBeTruthy();
  });

  it('loads all 4 exact HTTPS AI-generated shop items with repaired Inditex URLs, source user, no Swap/Studio Basics replacement, and sends all 4 to renderMultiGarmentOutfit', async () => {
    await AsyncStorage.setItem('tryon_consent_v1_user-mannequin-1', 'true');
    const dressedUrl =
      'https://worker.test/v1/tryon/results/private/' + manualSpec().mannequinBucketId + '/' + 'a'.repeat(64) + '.webp';
    mockedRender.mockResolvedValueOnce({
      success: true,
      resultUrl: dressedUrl,
      resultImage: dressedUrl,
      cacheHit: false,
      telemetry: { requestId: 'req-shop-4', totalMs: 500, passes: [] },
    });

    mockRouteParams = {
      sourceScreen: 'AIOutfit',
      initialItems: [
        {
          id: 'md-blazer-1',
          name: 'Massimo Dutti Wool Blazer',
          brand: 'Massimo Dutti',
          macroCategory: 'outerwear',
          slot: 'layer',
          imageUrl: 'https://static.massimodutti.net/assets/public/blazer.jpg',
        },
        {
          id: 'cos-shirt-1',
          name: 'COS Poplin Shirt',
          brand: 'COS',
          macroCategory: 'top',
          slot: 'top',
          imageUrl: 'https://lp2.hm.com/hmgoepprod/cos-shirt.jpg',
        },
        {
          id: 'zara-trousers-1',
          name: 'Zara Pleated Trousers',
          brand: 'Zara',
          macroCategory: 'bottom',
          slot: 'bottom',
          imageUrl: 'https://static.zara.net/assets/public/trousers.jpg&w=1024',
        },
        {
          id: 'zara-loafers-1',
          name: 'Zara Leather Loafers',
          brand: 'Zara',
          macroCategory: 'shoes',
          slot: 'shoes',
          imageUrl: 'https://static.zara.net/assets/public/loafers.png',
        },
      ],
    };

    const ui = render(<MannequinTryOnScreen />);
    await ui.findByTestId('mannequinBare');

    expect(ui.getByTestId('clearSlot-layer')).toBeTruthy();
    expect(ui.getByTestId('clearSlot-top')).toBeTruthy();
    expect(ui.getByTestId('clearSlot-bottom')).toBeTruthy();
    expect(ui.getByTestId('clearSlot-shoes')).toBeTruthy();
    expect(ui.queryByText('Swap')).toBeNull();
    expect(ui.queryByTestId('matchUnverifiedBtn')).toBeNull();

    await waitFor(() => expect(mockedRender).toHaveBeenCalledTimes(1));
    const sentGarments = mockedRender.mock.calls[0][0].garments;
    expect(sentGarments).toHaveLength(4);
    expect(sentGarments.map((g: { id: string; slot: string; source: string; imageUri: string }) => [g.slot, g.id, g.source, g.imageUri])).toEqual([
      ['bottom', 'zara-trousers-1', 'user', 'https://static.zara.net/assets/public/trousers.jpg?w=1024'],
      ['top', 'cos-shirt-1', 'user', 'https://lp2.hm.com/hmgoepprod/cos-shirt.jpg'],
      ['layer', 'md-blazer-1', 'user', 'https://static.massimodutti.net/assets/public/blazer.jpg'],
      ['shoes', 'zara-loafers-1', 'user', 'https://static.zara.net/assets/public/loafers.png'],
    ]);
  });

  it('renders ONLY the 1 user-selected item for single-item route navigation without padding Studio Basics', async () => {
    mockRouteParams = {
      sourceScreen: 'AIOutfit',
      initialItems: [
        {
          id: 'single-top-1',
          name: 'Linen Overshirt',
          macroCategory: 'top',
          imageUrl: 'https://cdn.example.com/overshirt.jpg',
        },
      ],
    };

    const ui = render(<MannequinTryOnScreen />);
    await ui.findByTestId('mannequinBare');

    expect(ui.getByTestId('clearSlot-layer')).toBeTruthy();
    expect(ui.queryByTestId('clearSlot-top')).toBeNull();
    expect(ui.queryByTestId('clearSlot-bottom')).toBeNull();
    expect(ui.queryByTestId('clearSlot-shoes')).toBeNull();

    fireEvent.press(ui.getByTestId('mannequinRenderCompositeBtn'));
    await ui.findByTestId('consentAgreeBtn');
    fireEvent.press(ui.getByTestId('consentAgreeBtn'));

    await waitFor(() => expect(mockedRender).toHaveBeenCalledTimes(1));
    expect(mockedRender.mock.calls[0][0].garments.map((g: { id: string; slot: string }) => [g.slot, g.id])).toEqual([
      ['layer', 'single-top-1'],
    ]);
  });

  it('fills the 4-piece default Studio Basics kit when opened with params: undefined', async () => {
    mockRouteParams = undefined;
    const ui = render(<MannequinTryOnScreen />);
    await ui.findByTestId('mannequinBare');

    expect(ui.getByTestId('clearSlot-layer')).toBeTruthy();
    expect(ui.getByTestId('clearSlot-top')).toBeTruthy();
    expect(ui.getByTestId('clearSlot-bottom')).toBeTruthy();
    expect(ui.getByTestId('clearSlot-shoes')).toBeTruthy();

    fireEvent.press(ui.getByTestId('mannequinRenderCompositeBtn'));
    await ui.findByTestId('consentAgreeBtn');
    fireEvent.press(ui.getByTestId('consentAgreeBtn'));

    await waitFor(() => expect(mockedRender).toHaveBeenCalledTimes(1));
    expect(mockedRender.mock.calls[0][0].garments.map((g: { id: string; slot: string }) => [g.slot, g.id])).toEqual([
      ['bottom', 'basic_brown_pants'],
      ['top', 'basic_white_tshirt'],
      ['layer', 'basic_navy_jacket'],
      ['shoes', 'basic_brown_loafers'],
    ]);
  });

  it('keeps all items when id is missing or when overshirt + shirt both arrive as top', async () => {
    mockRouteParams = {
      sourceScreen: 'AIOutfit',
      initialItems: [
        {
          name: 'Cotton Overshirt',
          macroCategory: 'top',
          imageUrl: 'https://cdn.example.com/overshirt.jpg',
        },
        {
          name: 'Poplin Shirt',
          macroCategory: 'top',
          imageUrl: 'https://cdn.example.com/shirt.jpg',
        },
        {
          name: 'Cargo Trousers',
          type: 'cargo',
          imageUrl: 'https://cdn.example.com/cargo.jpg',
        },
        {
          name: 'Leather Derbies',
          type: 'derbies',
          imageUrl: 'https://cdn.example.com/derbies.jpg',
        },
      ],
    };

    const ui = render(<MannequinTryOnScreen />);
    await ui.findByTestId('mannequinBare');

    expect(ui.getByTestId('clearSlot-layer')).toBeTruthy();
    expect(ui.getByTestId('clearSlot-top')).toBeTruthy();
    expect(ui.getByTestId('clearSlot-bottom')).toBeTruthy();
    expect(ui.getByTestId('clearSlot-shoes')).toBeTruthy();

    fireEvent.press(ui.getByTestId('mannequinRenderCompositeBtn'));
    await ui.findByTestId('consentAgreeBtn');
    fireEvent.press(ui.getByTestId('consentAgreeBtn'));

    await waitFor(() => expect(mockedRender).toHaveBeenCalledTimes(1));
    expect(mockedRender.mock.calls[0][0].garments.map((g: { id: string; slot: string }) => [g.slot, g.id])).toEqual([
      ['bottom', 'item-bottom-2'],
      ['top', 'item-top-1'],
      ['layer', 'item-layer-0'],
      ['shoes', 'item-shoes-3'],
    ]);
  });

  it('updates pieces and auto-drapes the new outfit when re-rendered with a second outfit params', async () => {
    await AsyncStorage.setItem('tryon_consent_v1_user-mannequin-1', 'true');
    const bucketId = manualSpec().mannequinBucketId;
    const look1Url = `https://worker.test/v1/tryon/results/private/${bucketId}/${'1'.repeat(64)}.webp`;
    const look2Url = `https://worker.test/v1/tryon/results/private/${bucketId}/${'2'.repeat(64)}.webp`;

    mockedRender
      .mockResolvedValueOnce({
        success: true,
        resultUrl: look1Url,
        resultImage: look1Url,
        cacheHit: false,
        telemetry: { requestId: 'req-look-1', totalMs: 300, passes: [] },
      })
      .mockResolvedValueOnce({
        success: true,
        resultUrl: look2Url,
        resultImage: look2Url,
        cacheHit: false,
        telemetry: { requestId: 'req-look-2', totalMs: 300, passes: [] },
      });

    mockRouteParams = {
      sourceScreen: 'AIOutfit',
      initialItems: [
        { id: 'look1-top', name: 'Look 1 Shirt', slot: 'top', imageUrl: 'https://cdn.example.com/look1-top.jpg' },
      ],
    };

    const ui = render(<MannequinTryOnScreen />);
    await waitFor(() => expect(mockedRender).toHaveBeenCalledTimes(1));
    expect(mockedRender.mock.calls[0][0].garments.map((g: { id: string }) => g.id)).toEqual(['look1-top']);

    mockRouteParams = {
      sourceScreen: 'AIOutfit',
      initialItems: [
        { id: 'look2-top', name: 'Look 2 Sweater', slot: 'top', imageUrl: 'https://cdn.example.com/look2-top.jpg' },
        { id: 'look2-bottom', name: 'Look 2 Chinos', slot: 'bottom', imageUrl: 'https://cdn.example.com/look2-bottom.jpg' },
      ],
    };

    ui.rerender(<MannequinTryOnScreen />);
    await waitFor(() => expect(mockedRender).toHaveBeenCalledTimes(2));
    expect(mockedRender.mock.calls[1][0].garments.map((g: { id: string }) => g.id)).toEqual([
      'look2-bottom',
      'look2-top',
    ]);
  });

  it('auto-fills 4-piece Studio Basics kit when opened empty and auto-drapes when opened with prior consent', async () => {
    await AsyncStorage.setItem('tryon_consent_v1_user-mannequin-1', 'true');
    const dressedUrl =
      'https://worker.test/v1/tryon/results/private/' + manualSpec().mannequinBucketId + '/' + 'd'.repeat(64) + '.webp';
    mockedRender.mockResolvedValueOnce({
      success: true,
      resultUrl: dressedUrl,
      resultImage: dressedUrl,
      cacheHit: true,
      telemetry: { requestId: 'req-auto', totalMs: 420, passes: [] },
    });

    mockRouteParams = { initialItems, sourceScreen: 'AIOutfit' };
    const ui = render(<MannequinTryOnScreen />);
    await waitFor(() => expect(mockedRender).toHaveBeenCalledTimes(1));
    expect(mockedRender.mock.calls[0][0].garments.map((g: { slot: string }) => g.slot)).toEqual([
      'bottom',
      'top',
      'layer',
      'shoes',
    ]);
    await ui.findByTestId('mannequinBare');
  });

  it('opens male-only Proportions modal, updates active profile bucket, and never exposes female/photo controls', async () => {
    const ui = render(<MannequinTryOnScreen />);
    await ui.findByTestId('mannequinBare');
    fireEvent.press(ui.getByTestId('mannequinFitBtn'));
    expect(ui.getByTestId('fitModal')).toBeTruthy();
    expect(ui.queryByTestId('model-female')).toBeNull();
    expect(ui.queryByTestId('mannequinUploadPhotoBtn')).toBeNull();

    fireEvent(ui.getByTestId('fit-height'), 'accessibilityAction', {
      nativeEvent: { actionName: 'increment' },
    });
    expect(selectActiveMannequinSpec(useBodyProfileStore.getState())?.mannequinBucketId).toBe(
      'm_h2_sh1_wt1_b1'
    );
    expect(selectActiveProfile(useBodyProfileStore.getState())?.gender).toBeUndefined();
    expect(ui.getByTestId('mannequinBare').props.source.uri).toContain('m_h2_sh1_wt1_b1');
  });

  it('checks entitlement before requesting a GPU render', async () => {
    mockRequireFeature.mockReturnValue(false);
    mockRouteParams = { initialItems };
    const ui = render(<MannequinTryOnScreen />);
    await ui.findByTestId('mannequinBare');
    fireEvent.press(ui.getByTestId('mannequinRenderCompositeBtn'));
    expect(mockRequireFeature).toHaveBeenCalledWith('tryOns');
    expect(mockedRender).not.toHaveBeenCalled();
  });

  it('persists one-time consent and opens Paywall on daily cap after an ordered 4-piece render request', async () => {
    mockedRender.mockRejectedValueOnce(new MannequinServiceError('Limited', 429, 'DAILY_QUOTA_EXCEEDED'));
    const ui = render(<MannequinTryOnScreen />);
    await ui.findByTestId('mannequinBare');
    fireEvent.press(ui.getByTestId('mannequinRenderCompositeBtn'));
    await ui.findByTestId('consentAgreeBtn');
    fireEvent.press(ui.getByTestId('consentAgreeBtn'));
    await waitFor(() => expect(mockNavigate).toHaveBeenCalledWith('Paywall'));
    expect(ui.queryByText(/midnight UTC/)).toBeNull();
    expect(mockedRender.mock.calls[0][0].garments.map((g: { slot: string }) => g.slot)).toEqual([
      'bottom',
      'top',
      'layer',
      'shoes',
    ]);
    expect(AsyncStorage.setItem).toHaveBeenCalledWith('tryon_consent_v1_user-mannequin-1', 'true');
  });

  it('refreshes the 3D preview for the same profile ID', async () => {
    const state = useBodyProfileStore.getState();
    const profile = state.createProfile('user-mannequin-1');
    state.setMannequinSpec(profile.id, manualSpec());
    const ui = render(<BodyProfileScreen />);
    await ui.findByTestId('mannequinBare');
    act(() => state.setMannequinSpec(profile.id, adjustFit(manualSpec(), { build: 3 })));
    await waitFor(() => expect(ui.getByTestId('mannequinBare').props.source.uri).toContain('_b3/'));
    fireEvent.press(ui.getByTestId('bodyProfileTryOnBtn'));
    expect(mockNavigate).toHaveBeenCalledWith('MannequinTryOn', { sourceScreen: 'BodyProfile' });
  });

  it('OutfitResultsView navigates to MannequinTryOn by default when onTryOn prop is omitted', () => {
    const navSpy = jest.fn();
    const fakeNav = { navigate: navSpy } as unknown as React.ContextType<typeof NavigationContext>;

    const view = render(
      <NavigationContext.Provider value={fakeNav}>
        <OutfitResultsView
          outfits={[
            {
              id: 'o1',
              mainImage: 'https://cdn.example.com/top.png',
              matchScore: 0.9,
              description: 'Clean smart casual look',
              items: [
                { id: 't1', name: 'White Shirt', image: 'https://cdn.example.com/top.png', type: 'top' },
                { id: 'b1', name: 'Navy Chinos', image: 'https://cdn.example.com/pants.png', type: 'bottom' },
              ],
            },
          ]}
          outfitVisuals={{}}
          onBack={jest.fn()}
          onSave={jest.fn()}
          onAddToCalendar={jest.fn()}
          onRetryVisual={jest.fn()}
        />
      </NavigationContext.Provider>
    );

    fireEvent.press(view.getByTestId('outfitResultsTryOn-o1'));
    expect(navSpy).toHaveBeenCalledWith(
      'MannequinTryOn',
      expect.objectContaining({
        sourceScreen: 'OutfitResultsView',
        initialItems: expect.arrayContaining([expect.objectContaining({ id: 't1', name: 'White Shirt' })]),
      })
    );
  });

  it('forwards fitCut and topTuck selections, shows fitActiveDot, and renders angles on demand with caching', async () => {
    await AsyncStorage.setItem('tryon_consent_v1_user-mannequin-1', 'true');
    const bucketId = manualSpec().mannequinBucketId;
    const frontUrl = 'https://worker.test/v1/tryon/results/private/' + bucketId + '/' + 'e'.repeat(64) + '.webp';
    const left34Url = 'https://worker.test/v1/tryon/results/private/' + bucketId + '/' + 'f'.repeat(64) + '.webp';
    mockedRender
      .mockResolvedValueOnce({
        success: true,
        resultUrl: frontUrl,
        resultImage: frontUrl,
        cacheHit: false,
        telemetry: { requestId: 'req-front', totalMs: 500, passes: [] },
      })
      .mockResolvedValueOnce({
        success: true,
        resultUrl: left34Url,
        resultImage: left34Url,
        cacheHit: false,
        telemetry: { requestId: 'req-34', totalMs: 450, passes: [] },
      });

    const ui = render(<MannequinTryOnScreen />);
    await ui.findByTestId('mannequinBare');
    expect(ui.queryByTestId('fitActiveDot')).toBeNull();

    fireEvent.press(ui.getByTestId('mannequinFitBtn'));
    fireEvent.press(ui.getByTestId('fitCut-slim'));
    fireEvent.press(ui.getByTestId('tuckPolicy-tucked'));
    fireEvent.press(ui.getByTestId('closeFitModalBtn'));
    expect(ui.getByTestId('fitActiveDot')).toBeTruthy();

    fireEvent.press(ui.getByTestId('mannequinRenderCompositeBtn'));
    await waitFor(() => expect(mockedRender).toHaveBeenCalledTimes(1));
    expect(mockedRender.mock.calls[0][0]).toMatchObject({
      angle: 'front',
      fitIntent: 'slim',
      tuckPolicy: 'tucked',
    });

    fireEvent.press(ui.getByTestId('angle-left34Url'));
    await waitFor(() => expect(mockedRender).toHaveBeenCalledTimes(2));
    expect(mockedRender.mock.calls[1][0]).toMatchObject({
      angle: 'left34',
      fitIntent: 'slim',
      tuckPolicy: 'tucked',
    });

    // Cached switch back to front and left34 should not re-fetch
    fireEvent.press(ui.getByTestId('angle-frontUrl'));
    fireEvent.press(ui.getByTestId('angle-left34Url'));
    expect(mockedRender).toHaveBeenCalledTimes(2);
  });
});
