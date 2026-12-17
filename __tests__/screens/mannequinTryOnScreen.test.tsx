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
  deriveMannequinFromPhoto,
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
    consentToPhotoAnalysis: jest.fn(async () => 'female'),
    deriveMannequinFromPhoto: jest.fn(),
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

const mockedDerive = deriveMannequinFromPhoto as jest.Mock;
const mockedRender = renderMultiGarmentOutfit as jest.Mock;
const mockedLaunchLibrary = ImagePicker.launchImageLibraryAsync as jest.Mock;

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

  it('keeps the incoming verified look selectable, replaces the shirt with outerwear and omits shoes', async () => {
    mockRouteParams = { initialItems, sourceScreen: 'AIOutfit' };
    const ui = render(<MannequinTryOnScreen />);
    await ui.findByTestId('mannequinBare');
    expect(ui.getByTestId('mannequinActiveChip-bottom')).toBeTruthy();
    expect(ui.getByTestId('mannequinActiveChip-layer')).toBeTruthy();
    expect(ui.queryByTestId('mannequinActiveChip-top')).toBeNull();
    expect(ui.queryByTestId('mannequinPickGarment-shoe')).toBeNull();
    fireEvent.press(ui.getByTestId('mannequinPickGarment-w-top-1'));
    expect(ui.queryByTestId('mannequinActiveChip-layer')).toBeNull();
    expect(ui.getByTestId('mannequinActiveChip-top')).toBeTruthy();
    fireEvent.press(ui.getByTestId('singleMode'));
    expect(ui.queryByTestId('mannequinActiveChip-bottom')).toBeNull();
    fireEvent.press(ui.getByTestId('multiMode'));
    fireEvent.press(ui.getByTestId('mannequinPickGarment-w-bottom-1'));
    expect(ui.getByTestId('mannequinActiveChip-bottom')).toBeTruthy();
    fireEvent.press(ui.getByTestId('mannequinClearAllBtn'));
    expect(ui.getByText(/Pick a garment/)).toBeTruthy();
  });

  it('does not pre-select unverified third-party shop items and shows the brand rights banner', async () => {
    mockRouteParams = {
      initialItems: [
        { id: 'shop-1', name: 'Brand Coat', imageUrl: 'https://shop.example.com/coat.jpg', category: 'outerwear' },
      ],
      sourceScreen: 'HomeScreen',
    };
    const ui = render(<MannequinTryOnScreen />);
    await ui.findByTestId('mannequinBare');
    expect(ui.getByTestId('shopRightsBanner')).toBeTruthy();
    expect(ui.queryByTestId('mannequinActiveChip-layer')).toBeNull();
    expect(ui.getByText(/Pick a garment/)).toBeTruthy();
  });

  it('maps fit edits to the active profile and never changes personal gender', async () => {
    const ui = render(<MannequinTryOnScreen />);
    await ui.findByTestId('mannequinBare');
    fireEvent.press(ui.getByTestId('fitTab'));
    fireEvent.press(ui.getByTestId('model-female'));
    fireEvent(ui.getByTestId('fit-height'), 'accessibilityAction', {
      nativeEvent: { actionName: 'increment' },
    });
    expect(selectActiveMannequinSpec(useBodyProfileStore.getState())?.mannequinBucketId).toBe(
      'f_h2_sh1_wt1_b1'
    );
    expect(selectActiveProfile(useBodyProfileStore.getState())?.gender).toBeUndefined();
    expect(ui.getByTestId('mannequinBare').props.source.uri).toContain('f_h2_sh1_wt1_b1');
  });

  it('uses consent and a selected model in Fit tab, defaults to CPU and displays localized accuracy note', async () => {
    mockedLaunchLibrary.mockResolvedValue({ canceled: false, assets: [{ uri: 'file:///photo.jpg' }] });
    mockedDerive.mockResolvedValue({
      bodySpec: { ...manualSpec('female'), source: 'mediapipe_cpu', unknowns: ['Lower legs cropped'] },
    });
    const ui = render(<MannequinTryOnScreen />);
    fireEvent.press(ui.getByTestId('fitTab'));
    fireEvent.press(ui.getByTestId('mannequinUploadPhotoBtn'));
    await ui.findByText(/Full-body framing in even lighting improves proportion accuracy\./);
    expect(ui.queryByText(/Lower legs cropped/)).toBeNull();
    expect(ui.getByTestId('mannequinUnknownsBanner').props.children).toContain(
      'Lower-body confidence: low'
    );
    expect(mockedDerive).toHaveBeenCalledWith(
      expect.objectContaining({
        photoProcessingConsent: true,
        genderModel: 'female',
        useVlmRefinement: false,
      })
    );
    expect(selectActiveMannequinSpec(useBodyProfileStore.getState())?.retainSourcePhoto).toBe(false);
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

  it('persists one-time consent and reports the daily cap after an ordered two-piece render request', async () => {
    mockedRender.mockRejectedValueOnce(new MannequinServiceError('Limited', 429, 'DAILY_QUOTA_EXCEEDED'));
    const ui = render(<MannequinTryOnScreen />);
    fireEvent.press(ui.getByTestId('sourceStudioTab'));
    fireEvent.press(ui.getByTestId('mannequinPickGarment-basic_white_tshirt'));
    fireEvent.press(ui.getByTestId('mannequinPickGarment-basic_brown_pants'));
    fireEvent.press(ui.getByTestId('mannequinRenderCompositeBtn'));
    await ui.findByTestId('consentAgreeBtn');
    fireEvent.press(ui.getByTestId('consentAgreeBtn'));
    await ui.findByText(/midnight UTC/);
    expect(mockedRender.mock.calls[0][0].garments.map((g: { slot: string }) => g.slot)).toEqual([
      'bottom',
      'top',
    ]);
    expect(AsyncStorage.setItem).toHaveBeenCalledWith('tryon_consent_v1_user-mannequin-1', 'true');
  });

  it('supports My Photo mode with personal photo selection and draping', async () => {
    mockedLaunchLibrary.mockResolvedValue({ canceled: false, assets: [{ uri: 'file:///me.jpg' }] });
    const personalResultUrl =
      'https://worker.test/v1/tryon/results/private/personal/' + 'c'.repeat(64) + '.webp';
    mockedRender.mockResolvedValueOnce({
      success: true,
      resultUrl: personalResultUrl,
      resultImage: personalResultUrl,
      cacheHit: false,
      telemetry: { requestId: 'req-1', totalMs: 1200, passes: [] },
    });
    const ui = render(<MannequinTryOnScreen />);
    fireEvent.press(ui.getByTestId('modePersonalBtn'));
    await ui.findByTestId('personalPhotoPlaceholder');
    fireEvent.press(ui.getByTestId('canvasPickPhotoBtn'));
    await ui.findByTestId('mannequinPersonalPhoto');
    fireEvent.press(ui.getByTestId('sourceStudioTab'));
    fireEvent.press(ui.getByTestId('mannequinPickGarment-basic_white_tshirt'));
    fireEvent.press(ui.getByTestId('mannequinRenderCompositeBtn'));
    await ui.findByTestId('consentAgreeBtn');
    fireEvent.press(ui.getByTestId('consentAgreeBtn'));
    await waitFor(() =>
      expect(mockedRender).toHaveBeenCalledWith(
        expect.objectContaining({
          mode: 'personal',
          personPhotoUri: 'file:///me.jpg',
          photoProcessingConsent: true,
        })
      )
    );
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
});
