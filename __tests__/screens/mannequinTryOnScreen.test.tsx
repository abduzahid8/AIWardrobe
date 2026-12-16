import React from 'react';
import { render, fireEvent, waitFor, act } from '@testing-library/react-native';
import { NavigationContext } from '@react-navigation/native';
import * as ImagePicker from 'expo-image-picker';

import MannequinTryOnScreen from '../../screens/MannequinTryOnScreen';
import BodyProfileScreen from '../../screens/BodyProfileScreen';
import OutfitResultsView from '../../features/outfit-generator/components/OutfitResultsView';
import useBodyProfileStore, { selectActiveMannequinSpec, selectActiveProfile } from '../../store/bodyProfileStore';
import {
  buildOfflineFallbackMannequinSpec,
  deriveMannequinFromPhoto,
  renderMultiGarmentOutfit,
} from '../../src/services/mannequinService';
import type { MannequinSpec } from '../../src/types/mannequin';
import { supabase } from '../../lib/supabase';

const mockNavigate = jest.fn();
const mockGoBack = jest.fn();
let mockRouteParams: Record<string, unknown> | undefined = {};
const mockRequireFeature = jest.fn((_feature?: string) => true);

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
      t: (key: string, opts?: string | { defaultValue?: string; [k: string]: unknown }) => {
        if (typeof opts === 'string') return lookup(key) || opts;
        let text = lookup(key) || opts?.defaultValue || key;
        if (opts && typeof opts === 'object') {
          for (const [k, v] of Object.entries(opts)) {
            if (k !== 'defaultValue') {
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
    session: null,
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
          imageUrl: 'https://cdn.example.com/linen-shirt.png',
          thumbnailUrl: 'https://cdn.example.com/linen-shirt.png',
        },
        {
          id: 'w-bottom-1',
          name: 'Pleated Chinos',
          category: 'bottom',
          subCategory: 'trousers',
          imageUrl: 'https://cdn.example.com/chinos.png',
          thumbnailUrl: 'https://cdn.example.com/chinos.png',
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

function makeDerivedSpec(overrides: Partial<MannequinSpec> = {}): MannequinSpec {
  const base = buildOfflineFallbackMannequinSpec({
    heightCm: 178,
    weightKg: 76,
    bodyType: 'mesomorph',
    gender: 'male',
  });
  return {
    ...base,
    id: 'mq_derived_777',
    sourcePhotoSha256: 'deadbeef1234',
    derivationMethod: 'cv_silhouette_v1',
    estimatedMeasurementsCm: {
      ...base.estimatedMeasurementsCm,
      heightCm: 178,
      chestCm: 102,
      waistCm: 81,
      hipsCm: 97,
      shoulderWidthCm: 47,
    },
    confidence: {
      overall: 'high',
      score: 0.89,
      perZone: {
        shoulders: 'high',
        torso: 'high',
        waistHips: 'medium',
        legs: 'low',
        skinTone: 'high',
      },
    },
    unknowns: ['lower_legs_cropped'],
    ...overrides,
  };
}

beforeEach(() => {
  jest.clearAllMocks();
  mockRouteParams = undefined;
  mockRequireFeature.mockReturnValue(true);
  useBodyProfileStore.getState().reset();
});

describe('MannequinTryOnScreen', () => {
  it('renders multi-slot initialItems on MannequinCanvas and displays honest fit disclaimer & privacy default', () => {
    mockRouteParams = {
      sourceScreen: 'AIOutfit',
      initialItems: [
        { id: 'top-1', name: 'Oxford Shirt', category: 'top', imageUrl: 'https://cdn.example.com/top.png' },
        { id: 'layer-1', name: 'Navy Blazer', category: 'outerwear', imageUrl: 'https://cdn.example.com/layer.png' },
        { id: 'bottom-1', name: 'Wool Trousers', category: 'bottom', imageUrl: 'https://cdn.example.com/bottom.png' },
        { id: 'shoes-1', name: 'Loafers', category: 'shoes', imageUrl: 'https://cdn.example.com/shoes.png' },
      ],
    };

    const view = render(<MannequinTryOnScreen />);

    expect(view.getByTestId('mannequin-tryon-canvas-layer-top-top-1')).toBeTruthy();
    expect(view.getByTestId('mannequin-tryon-canvas-layer-layer-layer-1')).toBeTruthy();
    expect(view.getByTestId('mannequin-tryon-canvas-layer-bottom-bottom-1')).toBeTruthy();
    expect(view.getByTestId('mannequin-tryon-canvas-layer-shoes-shoes-1')).toBeTruthy();

    expect(view.getByTestId('mannequinPrivacyNotice')).toBeTruthy();
    expect(view.getByText(/retainSourcePhoto: false/i)).toBeTruthy();
    expect(view.getByTestId('mannequinFitDisclaimer')).toBeTruthy();
    expect(view.getByText(/never feeds FitEvidence/i)).toBeTruthy();
  });

  it('derives MannequinSpec from uploaded photo without manual entry, persists to bodyProfileStore, and surfaces unknowns', async () => {
    const derived = makeDerivedSpec();
    mockedLaunchLibrary.mockResolvedValueOnce({
      canceled: false,
      assets: [{ uri: 'file:///DCIM/real_person.jpg' }],
    });
    mockedDerive.mockResolvedValueOnce({
      success: true,
      mannequinSpec: derived,
      cached: false,
      elapsedMs: 142,
      offlineFallback: false,
      transport: 'express',
    });

    const view = render(<MannequinTryOnScreen />);

    await act(async () => {
      fireEvent.press(view.getByTestId('mannequinUploadPhotoBtn'));
    });

    await waitFor(() => {
      expect(mockedDerive).toHaveBeenCalledWith(
        expect.objectContaining({ photoUri: 'file:///DCIM/real_person.jpg' }),
        expect.any(Object),
      );
    });

    const persistedSpec = selectActiveMannequinSpec(useBodyProfileStore.getState());
    const persistedProfile = selectActiveProfile(useBodyProfileStore.getState());
    expect(persistedSpec?.id).toBe('mq_derived_777');
    expect(persistedProfile?.privacy.retainSourcePhoto).toBe(false);
    expect(JSON.stringify(persistedProfile)).not.toContain('real_person.jpg');

    expect(view.getByTestId('mannequinMethodBadge')).toBeTruthy();
    expect(view.getByText('Photo CV')).toBeTruthy();
    expect(view.getByText('mesomorph')).toBeTruthy();
    expect(view.getByText('178 cm')).toBeTruthy();
    expect(view.getByText('47 cm')).toBeTruthy();
    expect(view.getByText('102 cm')).toBeTruthy();
    expect(view.getByTestId('mannequinSkinToneBadge')).toBeTruthy();
    expect(view.getByTestId('mannequinUnknownsBanner')).toBeTruthy();
    expect(view.getByText(/Lower Legs Cropped/i)).toBeTruthy();
  });

  it('allows picking/clearing multi-garment slots, toggling tuckPolicy, and rendering HD composite', async () => {
    mockedRender.mockResolvedValueOnce({
      success: true,
      resultImage: 'data:image/png;base64,HDCOMPOSITE==',
      mannequinId: 'mq_1',
      width: 768,
      height: 1024,
      zOrder: ['bottom', 'top'],
      placements: [],
      diagnostics: {
        cacheHits: { mannequin: true, garments: 1 },
        timingsMs: { mannequinRender: 10, garmentPrep: 25, composite: 20, total: 55 },
        warnings: [],
      },
    });

    const view = render(<MannequinTryOnScreen />);

    // Pick wardrobe top
    fireEvent.press(view.getByTestId('mannequinPickGarment-w-top-1'));
    expect(view.getByTestId('mannequin-tryon-canvas-layer-top-w-top-1')).toBeTruthy();

    // Toggle tucked/untucked on top
    fireEvent.press(view.getByTestId('mannequinToggleTuckBtn'));
    expect(view.getByText('Tucked')).toBeTruthy();

    // Switch to bottom tab and pick wardrobe chinos
    fireEvent.press(view.getByTestId('mannequinSlotTab-bottom'));
    fireEvent.press(view.getByTestId('mannequinPickGarment-w-bottom-1'));
    expect(view.getByTestId('mannequin-tryon-canvas-layer-bottom-w-bottom-1')).toBeTruthy();

    // Render HD Composite
    await act(async () => {
      fireEvent.press(view.getByTestId('mannequinRenderCompositeBtn'));
    });

    await waitFor(() => {
      expect(mockedRender).toHaveBeenCalledWith(
        expect.objectContaining({
          garments: expect.arrayContaining([
            expect.objectContaining({ id: 'w-top-1', slot: 'top', tuckPolicy: 'tucked' }),
            expect.objectContaining({ id: 'w-bottom-1', slot: 'bottom' }),
          ]),
        }),
      );
    });

    expect(view.getByTestId('mannequin-tryon-canvas-composite')).toBeTruthy();
    expect(view.getByTestId('mannequinCompositeMeta')).toBeTruthy();
    expect(view.getByText(/55 ms/)).toBeTruthy();

    // Clear bottom slot
    fireEvent.press(view.getByTestId('mannequinClearSlot-bottom'));
    expect(view.queryByTestId('mannequin-tryon-canvas-layer-bottom-w-bottom-1')).toBeNull();
  });

  it('enforces subscription gate before calling renderMultiGarmentOutfit', async () => {
    mockRequireFeature.mockReturnValue(false);
    mockRouteParams = {
      initialItems: [{ id: 'top-1', name: 'Tee', category: 'top', imageUrl: 'https://cdn.example.com/t.png' }],
    };

    const view = render(<MannequinTryOnScreen />);
    await act(async () => {
      fireEvent.press(view.getByTestId('mannequinRenderCompositeBtn'));
    });

    expect(mockRequireFeature).toHaveBeenCalledWith('tryOns');
    expect(mockedRender).not.toHaveBeenCalled();
  });

  it('resolves AIOutfitmaker multi-field items and InspoScreen garmentType items to exact slots without overwriting top', () => {
    mockRouteParams = {
      sourceScreen: 'AIOutfit',
      initialItems: [
        {
          id: 'ai-top-1',
          name: 'Oxford Shirt',
          category: 'tops',
          macroCategory: 'top',
          type: 'tops',
          imageUrl: 'https://cdn.example.com/ox.png',
        },
        {
          id: 'ai-bottom-1',
          name: 'Tailored Wool Slacks',
          category: 'bottoms',
          macroCategory: 'bottom',
          type: 'bottoms',
          imageUrl: 'https://cdn.example.com/slacks.png',
        },
        {
          id: 'ai-acc-1',
          name: 'Silk Pocket Square',
          category: 'accessories',
          macroCategory: 'other',
          type: 'accessories',
          imageUrl: 'https://cdn.example.com/pocket-square.png',
        },
      ],
    };

    const aiView = render(<MannequinTryOnScreen />);
    expect(aiView.getByTestId('mannequin-tryon-canvas-layer-top-ai-top-1')).toBeTruthy();
    expect(aiView.getByTestId('mannequin-tryon-canvas-layer-bottom-ai-bottom-1')).toBeTruthy();
    expect(aiView.getByTestId('mannequin-tryon-canvas-layer-accessory-ai-acc-1')).toBeTruthy();

    mockRouteParams = {
      sourceScreen: 'Inspo',
      initialItems: [
        {
          id: 'inspo-bottom-1',
          name: 'Wide Leg Linen',
          garmentType: 'lower_body',
          imageUrl: 'https://cdn.example.com/linen-pants.png',
        },
      ],
    };

    const inspoBottomView = render(<MannequinTryOnScreen />);
    expect(inspoBottomView.getByTestId('mannequin-tryon-canvas-layer-bottom-inspo-bottom-1')).toBeTruthy();

    mockRouteParams = {
      sourceScreen: 'Inspo',
      initialItems: [
        {
          id: 'inspo-dress-1',
          name: 'Evening Midi',
          garmentType: 'dresses',
          imageUrl: 'https://cdn.example.com/midi-dress.png',
        },
      ],
    };

    const inspoDressView = render(<MannequinTryOnScreen />);
    expect(inspoDressView.getByTestId('mannequin-tryon-canvas-layer-dress-inspo-dress-1')).toBeTruthy();

    // macroCategory='other' must not swallow a real dress/bottom item before checking category/name
    mockRouteParams = {
      sourceScreen: 'AIOutfit',
      initialItems: [
        {
          id: 'other-dress-1',
          name: 'Silk Evening Gown',
          macroCategory: 'other',
          category: 'dresses',
          imageUrl: 'https://cdn.example.com/gown.png',
        },
      ],
    };
    const otherDressView = render(<MannequinTryOnScreen />);
    expect(otherDressView.getByTestId('mannequin-tryon-canvas-layer-dress-other-dress-1')).toBeTruthy();
  });

  it('keeps brought-in look items toggleable off/on, supports clear-all, empty slot state, and Save & Return', () => {
    mockRouteParams = {
      sourceScreen: 'Inspo',
      initialItems: [
        {
          id: 'look-bottom-9',
          name: 'Tailored Pleated Trousers',
          garmentType: 'lower_body',
          imageUrl: 'https://cdn.example.com/look-trousers.png',
        },
        {
          id: 'look-top-9',
          name: 'Cashmere Crewneck',
          garmentType: 'upper_body',
          imageUrl: 'https://cdn.example.com/look-top.png',
        },
      ],
    };

    const view = render(<MannequinTryOnScreen />);
    // Both look items active & visible in active summary chips
    expect(view.getByTestId('mannequinActiveChip-top')).toBeTruthy();
    expect(view.getByTestId('mannequinActiveChip-bottom')).toBeTruthy();

    // Tapping an already-selected look item in the picker toggles it off, and tapping again restores it
    fireEvent.press(view.getByTestId('mannequinPickGarment-look-top-9'));
    expect(view.queryByTestId('mannequin-tryon-canvas-layer-top-look-top-9')).toBeNull();
    fireEvent.press(view.getByTestId('mannequinPickGarment-look-top-9'));
    expect(view.getByTestId('mannequin-tryon-canvas-layer-top-look-top-9')).toBeTruthy();

    // Clear all removes every active garment
    fireEvent.press(view.getByTestId('mannequinClearAllBtn'));
    expect(view.queryByTestId('mannequinActiveGarmentChips')).toBeNull();

    // Empty slot displays clear empty-state message (no bundled/wardrobe dresses)
    fireEvent.press(view.getByTestId('mannequinSlotTab-dress'));
    expect(view.getByTestId('mannequinEmptySlot-dress')).toBeTruthy();

    // Save Mannequin & Return persists spec and returns via goBack
    fireEvent.press(view.getByTestId('mannequinSaveReturnBtn'));
    expect(selectActiveMannequinSpec(useBodyProfileStore.getState())).toBeTruthy();
    expect(mockGoBack).toHaveBeenCalledTimes(1);
  });
});

describe('BodyProfileScreen & OutfitResultsView integration', () => {
  it('BodyProfileScreen auto-derives from photo and syncs measurements + mannequinSpec to body-profiles', async () => {
    const derived = makeDerivedSpec();
    mockedLaunchLibrary.mockResolvedValueOnce({
      canceled: false,
      assets: [{ uri: 'file:///DCIM/body.jpg' }],
    });
    mockedDerive.mockResolvedValueOnce({
      success: true,
      mannequinSpec: derived,
      cached: false,
      elapsedMs: 110,
      offlineFallback: false,
      transport: 'express',
    });

    const invokeMock = jest.fn().mockResolvedValue({ data: { success: true }, error: null });
    (supabase as unknown as { functions?: { invoke: jest.Mock } }).functions = { invoke: invokeMock };

    const view = render(<BodyProfileScreen />);
    expect(view.getByTestId('bodyProfileMannequinCanvas')).toBeTruthy();

    await act(async () => {
      fireEvent.press(view.getByTestId('bodyProfileDerivePhotoBtn'));
    });

    await waitFor(() => {
      expect(mockedDerive).toHaveBeenCalled();
    });

    await act(async () => {
      fireEvent.press(view.getByText('Save Profile'));
    });

    await waitFor(() => {
      expect(invokeMock).toHaveBeenCalledWith(
        'body-profiles',
        expect.objectContaining({
          body: expect.objectContaining({
            action: 'create',
            profile: expect.objectContaining({
              measurements: expect.objectContaining({
                chest: expect.objectContaining({ valueCm: 102 }),
              }),
              mannequinSpec: expect.objectContaining({ id: 'mq_derived_777' }),
            }),
          }),
        }),
      );
    });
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
      </NavigationContext.Provider>,
    );

    fireEvent.press(view.getByTestId('outfitResultsTryOn-o1'));
    expect(navSpy).toHaveBeenCalledWith(
      'MannequinTryOn',
      expect.objectContaining({
        sourceScreen: 'OutfitResultsView',
        initialItems: expect.arrayContaining([
          expect.objectContaining({ id: 't1', name: 'White Shirt' }),
        ]),
      }),
    );
  });
});
