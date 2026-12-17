import React from 'react';
import { act, render } from '@testing-library/react-native';
import en from '../../i18n/locales/en.json';
import ru from '../../i18n/locales/ru.json';
import type { ResolvedOutfitPreview } from '../../src/utils/thinkingArchitecture';

let mockLocale: 'en' | 'ru' = 'en';
const mockUseReducedMotion = jest.fn(() => false);
const mockCancelAnimation = jest.fn();
const mockInterpolateColor = jest.fn(
  (_value: number, _input: number[], output: string[]) => output[0] ?? 'transparent',
);
const mockWithDelay = jest.fn((_delay: number, animation: unknown) => animation);
const mockWithRepeat = jest.fn((animation: unknown) => animation);
const mockWithSequence = jest.fn((...animations: unknown[]) => animations[animations.length - 1]);
const mockWithSpring = jest.fn((toValue: number) => toValue);
const mockWithTiming = jest.fn((toValue: number) => toValue);
const mockExpoImage = jest.fn((_props: Record<string, unknown>) => null);
const mockExpoImagePrefetch = jest.fn(
  (
    _urls: string[],
    _options?: string | { cachePolicy?: string; headers?: Record<string, string> },
  ) => Promise.resolve(true),
);

jest.mock('react-native-reanimated', () => {
  const ReactActual = require('react');
  const { View: RNView } = require('react-native');
  return {
    __esModule: true,
    default: {
      View: RNView,
    },
    Easing: {
      linear: jest.fn(),
      cubic: jest.fn(),
      sin: jest.fn(),
      bezier: jest.fn(() => jest.fn()),
      in: jest.fn(() => jest.fn()),
      out: jest.fn(() => jest.fn()),
      inOut: jest.fn(() => jest.fn()),
    },
    cancelAnimation: (sv: unknown) => mockCancelAnimation(sv),
    interpolateColor: (value: number, input: number[], output: string[]) =>
      mockInterpolateColor(value, input, output),
    useAnimatedStyle: (fn: () => Record<string, unknown>) => fn(),
    useReducedMotion: () => mockUseReducedMotion(),
    useSharedValue: <T,>(initial: T) => ReactActual.useRef({ value: initial }).current,
    withDelay: (delay: number, animation: unknown) => mockWithDelay(delay, animation),
    withRepeat: (animation: unknown) => mockWithRepeat(animation),
    withSequence: (...animations: unknown[]) => mockWithSequence(...animations),
    withSpring: (toValue: number) => mockWithSpring(toValue),
    withTiming: (toValue: number) => mockWithTiming(toValue),
  };
});

jest.mock('react-i18next', () => {
  const enLocale = require('../../i18n/locales/en.json');
  const ruLocale = require('../../i18n/locales/ru.json');
  const resolveKey = (key: string, options?: Record<string, unknown>): string => {
    const activeLocale = mockLocale === 'ru' ? ruLocale : enLocale;
    const parts = key.split('.');
    let cursor: unknown = activeLocale;
    for (const part of parts) {
      if (cursor && typeof cursor === 'object' && part in cursor) {
        cursor = (cursor as Record<string, unknown>)[part];
      } else {
        cursor = undefined;
        break;
      }
    }
    let text =
      typeof cursor === 'string'
        ? cursor
        : typeof options?.defaultValue === 'string'
          ? options.defaultValue
          : key;
    if (options) {
      for (const [optKey, optVal] of Object.entries(options)) {
        if (optKey !== 'defaultValue' && optKey !== 'lng') {
          text = text.replace(new RegExp(`\\{\\{${optKey}\\}\\}`, 'g'), String(optVal));
        }
      }
    }
    return text;
  };
  const i18nMock = { t: resolveKey };
  return {
    useTranslation: () => ({ t: resolveKey, i18n: i18nMock }),
  };
});

jest.mock('expo-linear-gradient', () => {
  const { View: RNView } = require('react-native');
  return { LinearGradient: RNView };
});

jest.mock('@expo/vector-icons', () => {
  const { View: RNView } = require('react-native');
  return { Ionicons: RNView };
});

jest.mock('@expo/vector-icons/Ionicons', () => {
  const { View: RNView } = require('react-native');
  return { __esModule: true, default: RNView };
});

jest.mock('../../src/components/MediaImage', () => {
  const ExpoImage = (props: Record<string, unknown>) => {
    mockExpoImage(props);
    return null;
  };
  ExpoImage.prefetch = (
    urls: string[],
    options?: string | { cachePolicy?: string; headers?: Record<string, string> },
  ) => mockExpoImagePrefetch(urls, options);
  return { ExpoImage };
});

import AIThinkingAnimation, { type ClothingItem } from '../../components/AIThinkingAnimation';

function renderedUris(): string[] {
  return mockExpoImage.mock.calls
    .map(([p]) => (p.source as { uri?: string })?.uri)
    .filter((uri): uri is string => Boolean(uri));
}

function expectNoExplanationCard(view: ReturnType<typeof render>) {
  expect(view.queryByTestId('aiThinkingExplainCard')).toBeNull();
  expect(view.queryByTestId('aiThinkingTitle')).toBeNull();
  expect(view.queryByTestId('aiThinkingBody')).toBeNull();
  expect(view.getByTestId('aiThinkingProgressTrack')).toBeTruthy();
}

describe('AIThinkingAnimation (Kinetic Reasoning Atelier)', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    mockLocale = 'en';
    mockUseReducedMotion.mockReturnValue(false);
  });

  afterEach(() => {
    jest.useRealTimers();
  });

  it('renders Stage 1 dual runways (>4 URIs, zero remounts), optical lens, 4-slot assembly dock, and pinned anchor without explanation card', () => {
    jest.useFakeTimers();

    const richPool: ClothingItem[] = [
      { id: 't1', image: 'https://cdn.shopify.com/s/files/shirt-1.jpg', macroCategory: 'top' },
      { id: 't2', image: 'https://cdn.shopify.com/s/files/shirt-2.jpg', macroCategory: 'top' },
      { id: 'o1', image: 'https://cdn.allsaints.com/image/upload/f_auto/coat-1', macroCategory: 'outerwear' },
      { id: 'o2', image: 'https://cdn.example.com/jacket-2.png', macroCategory: 'outerwear' },
      { id: 'b1', image: 'https://cdn.example.com/trousers-1.png', macroCategory: 'bottom' },
      { id: 'b2', image: 'https://cdn.example.com/trousers-2.png', macroCategory: 'bottom' },
      { id: 's1', image: 'https://cdn.example.com/loafers-1.png', macroCategory: 'shoes' },
      { id: 's2', image: 'https://cdn.shopify.com/s/files/swap-boots.jpg', macroCategory: 'shoes' },
      { id: 'extra1', image: 'https://cdn.example.com/extra-blazer.png', macroCategory: 'outerwear' },
    ];

    const view = render(
      <AIThinkingAnimation
        engine="stylist6cloud"
        nvidiaVisual
        poolCount={142}
        poolHasMore
        clothingItems={richPool}
        anchorItem={{
          id: 'anchor-top',
          name: 'Pinned Linen Shirt',
          macroCategory: 'top',
          image: 'https://cdn.shopify.com/s/files/pinned-shirt.jpg',
        }}
        styleName="Old Money"
        occasionLabel="Dinner"
        weather={{ temp: 18 }}
      />,
    );

    expectNoExplanationCard(view);
    expect(view.getByTestId('aiThinkingPipeline')).toBeTruthy();
    expect(view.getByTestId('aiThinkingStage1')).toBeTruthy();
    expect(view.getByTestId('aiThinkingFunnelPill')).toBeTruthy();
    expect(view.getByTestId('aiThinkingCompassRing')).toBeTruthy();
    expect(view.getByTestId('aiThinkingSelectionDock')).toBeTruthy();
    expect(view.getByTestId('aiThinkingAnchorTile')).toBeTruthy();
    expect(view.getByText('Scanning 142+ pieces')).toBeTruthy();
    expect(view.getByText('Old Money · Dinner · 18°C')).toBeTruthy();

    const prefetchedUrls = mockExpoImagePrefetch.mock.calls.flatMap(([urls]) => urls);
    expect(prefetchedUrls).toContain('https://cdn.shopify.com/s/files/pinned-shirt.jpg');
    expect(prefetchedUrls).toContain('https://cdn.shopify.com/s/files/swap-boots.jpg');
    expect(new Set(prefetchedUrls).size).toBeGreaterThan(4);

    // 16 upper + 16 lower runway cards + 4 assembly dock slots = 36 image mounts with >4 unique URIs
    expect(mockExpoImage).toHaveBeenCalledTimes(36);
    const initialUris = renderedUris();
    expect(new Set(initialUris).size).toBeGreaterThan(4);
    expect(initialUris).toContain('https://cdn.shopify.com/s/files/pinned-shirt.jpg');

    // Advancing inside Stage 1 triggers zero image source mutations or remounts
    mockExpoImage.mockClear();
    act(() => {
      jest.advanceTimersByTime(3000);
    });
    expect(mockExpoImage).not.toHaveBeenCalled();
  });

  it('resolves native Russian aiThinking.* localization across tabs, directions, and telemetry', () => {
    mockLocale = 'ru';

    const view = render(<AIThinkingAnimation engine="stylist6cloud" nvidiaVisual poolCount={80} />);

    expectNoExplanationCard(view);
    expect(view.getByText(ru.aiThinking.atelierTab1)).toBeTruthy();
    expect(view.getByText(ru.aiThinking.atelierTab2Visual)).toBeTruthy();
    expect(view.getByText(ru.aiThinking.atelierTab3)).toBeTruthy();
    expect(view.getByText(ru.aiThinking.atelierDir1)).toBeTruthy();
    expect(view.getByText(ru.aiThinking.atelierDir2)).toBeTruthy();
    expect(view.getByText(ru.aiThinking.atelierDir3)).toBeTruthy();
    expect(view.getByText(ru.aiThinking.funnelComposePool.replace('{{poolLabel}}', '80'))).toBeTruthy();
  });

  it('renders distinct bundled basic_*.png assets across runways + assembly dock (36 images) and Stage 3 spread (12 images) when clothingItems is empty', () => {
    jest.useFakeTimers();

    const view = render(<AIThinkingAnimation engine="stylist6cloud" nvidiaVisual clothingItems={[]} />);

    expectNoExplanationCard(view);
    expect(view.getByTestId('aiThinkingStage1')).toBeTruthy();
    expect(view.getByTestId('aiThinkingSelectionDock')).toBeTruthy();
    expect(mockExpoImagePrefetch).not.toHaveBeenCalled();
    // 16 upper + 16 lower + 4 dock = 36 bundled garment images
    expect(mockExpoImage).toHaveBeenCalledTimes(36);

    const renderedSources = mockExpoImage.mock.calls.map(([props]) => props.source);
    expect(new Set(renderedSources).size).toBeGreaterThanOrEqual(4);
    for (const src of renderedSources) {
      const typed = src as number | { testUri?: string; uri?: string };
      expect(typed).toBeTruthy();
      expect(
        typeof typed === 'number' || (typeof typed === 'object' && typeof typed.testUri === 'string'),
      ).toBe(true);
    }

    mockExpoImage.mockClear();
    act(() => {
      jest.advanceTimersByTime(11000);
    });
    expectNoExplanationCard(view);
    expect(view.getByTestId('aiThinkingStage2')).toBeTruthy();
    expect(mockExpoImage).toHaveBeenCalledTimes(21);

    mockExpoImage.mockClear();
    act(() => {
      jest.advanceTimersByTime(14000);
    });
    expectNoExplanationCard(view);
    expect(view.getByTestId('aiThinkingStage3')).toBeTruthy();
    expect(view.getByTestId('aiThinkingEditorFan')).toBeTruthy();
    expect(view.getByTestId('aiThinkingCuratedTray')).toBeTruthy();
    expect(mockExpoImage).toHaveBeenCalledTimes(12);
  });

  it('renders a pinned anchorItem.image inside its dock slot via productImageLoadSource', () => {
    const view = render(
      <AIThinkingAnimation
        engine="stylist6cloud"
        nvidiaVisual
        anchorItem={{
          id: 'anchor-1',
          name: 'Navy Wool Blazer',
          macroCategory: 'outerwear',
          image: 'https://cdn.shopify.com/s/files/anchor-blazer.jpg',
        }}
      />,
    );

    expect(view.getByTestId('aiThinkingAnchorTile')).toBeTruthy();
    const sources = mockExpoImage.mock.calls.map(([p]) => p.source);
    expect(sources).toContainEqual({
      uri: 'https://cdn.shopify.com/s/files/anchor-blazer.jpg',
      headers: { Accept: 'image/jpeg' },
      cacheKey: 'aiw-native-jpeg-v2:https://cdn.shopify.com/s/files/anchor-blazer.jpg',
    });
  });

  it('runs simultaneous directional exits/enters across 0 -> 1 (680ms overlap, zero duplicate testIDs) -> surgical swap -> 2 with curated tray', () => {
    jest.useFakeTimers();

    const pool: ClothingItem[] = [
      { id: 't1', image: 'https://cdn.shopify.com/s/files/s2-top-1.jpg', macroCategory: 'top' },
      { id: 't2', image: 'https://cdn.shopify.com/s/files/s2-top-2.jpg', macroCategory: 'top' },
      { id: 'o1', image: 'https://cdn.example.com/s2-layer-1.png', macroCategory: 'outerwear' },
      { id: 'b1', image: 'https://cdn.example.com/s2-bottom-1.png', macroCategory: 'bottom' },
      { id: 's1', image: 'https://cdn.example.com/s2-shoes-1.png', macroCategory: 'shoes' },
      { id: 's2', image: 'https://cdn.shopify.com/s/files/s2-shoes-2.jpg', macroCategory: 'shoes' },
    ];

    const view = render(
      <AIThinkingAnimation
        engine="stylist6cloud"
        nvidiaVisual
        clothingItems={pool}
        anchorItem={{
          id: 'anchor-top',
          name: 'Pinned Shirt',
          macroCategory: 'top',
          image: 'https://cdn.shopify.com/s/files/pinned-top.jpg',
        }}
      />,
    );

    // 0ms: Stage 1 active
    expectNoExplanationCard(view);
    expect(view.getByTestId('aiThinkingStage1')).toBeTruthy();
    expect(view.getByTestId('aiThinkingSelectionDock')).toBeTruthy();
    expect(view.getAllByTestId('aiThinkingAnchorTile')).toHaveLength(1);

    // 11000ms: Stage 2 enters simultaneously while Stage 1 exits cleanly (zero duplicate testIDs during 680ms window)
    mockExpoImage.mockClear();
    act(() => {
      jest.advanceTimersByTime(11000);
    });
    expectNoExplanationCard(view);
    expect(view.queryByTestId('aiThinkingStage1')).toBeNull();
    expect(view.queryByTestId('aiThinkingSelectionDock')).toBeNull();
    expect(view.getByTestId('aiThinkingStage2')).toBeTruthy();
    expect(view.getByTestId('aiThinkingViewfinder')).toBeTruthy();
    expect(view.getByTestId('aiThinkingDecisionAxes')).toBeTruthy();
    expect(view.getByTestId('aiThinkingSwapOutgoing')).toBeTruthy();
    expect(view.getByTestId('aiThinkingSwapIncoming')).toBeTruthy();
    expect(view.getAllByTestId('aiThinkingAnchorTile')).toHaveLength(1);
    expect(view.queryByTestId('aiThinkingSwapBadge')).toBeNull();
    expect(new Set(renderedUris()).size).toBeGreaterThan(4);

    // Complete 680ms exit window cleanly
    act(() => {
      jest.advanceTimersByTime(680);
    });
    expect(view.getByTestId('aiThinkingStage2')).toBeTruthy();

    // 16200ms (+4520ms): Surgical swap badge appears
    act(() => {
      jest.advanceTimersByTime(4520);
    });
    expect(view.getByTestId('aiThinkingSwapBadge')).toBeTruthy();

    // 25000ms (+8800ms): Stage 3 enters simultaneously as Stage 2 exits with zero Stage 2 image remounts
    act(() => {
      jest.advanceTimersByTime(8799);
    });
    mockExpoImage.mockClear();
    act(() => {
      jest.advanceTimersByTime(1);
    });
    expectNoExplanationCard(view);
    expect(view.queryByTestId('aiThinkingStage2')).toBeNull();
    expect(view.getByTestId('aiThinkingStage3')).toBeTruthy();
    expect(view.getByTestId('aiThinkingEditorFan')).toBeTruthy();
    expect(view.getByTestId('aiThinkingCuratedTray')).toBeTruthy();
    expect(mockExpoImage).toHaveBeenCalledTimes(12);
  });

  it('renders Live Real Reveal immediately when resolvedOutfits updates with 2 or 3 real outfits', () => {
    const twoOutfits: ResolvedOutfitPreview[] = [
      {
        id: 'look-a',
        title: 'Tailored Navy',
        items: [
          { id: 'a1', image: 'https://cdn.shopify.com/s/files/shirt.jpg', slot: 'top' },
          { id: 'a2', image: 'https://cdn.example.com/trousers.png', slot: 'bottom' },
        ],
      },
      {
        id: 'look-b',
        title: 'Smart Layer',
        items: [
          { id: 'b1', image: 'https://cdn.allsaints.com/image/upload/f_auto/coat', slot: 'outerwear' },
          { id: 'b2', image: 'https://cdn.example.com/loafers.png', slot: 'shoes' },
        ],
      },
    ];

    const view = render(<AIThinkingAnimation engine="stylist6cloud" nvidiaVisual />);
    expect(view.queryByTestId('aiThinkingReveal')).toBeNull();

    mockExpoImage.mockClear();
    view.rerender(
      <AIThinkingAnimation
        engine="stylist6cloud"
        nvidiaVisual
        resolvedOutfits={twoOutfits}
      />,
    );

    expectNoExplanationCard(view);
    expect(view.getByTestId('aiThinkingReveal')).toBeTruthy();
    expect(view.queryByTestId('aiThinkingFunnelPill')).toBeNull();
    expect(view.getByTestId('aiThinkingLookCard-0')).toBeTruthy();
    expect(view.getByTestId('aiThinkingLookCard-1')).toBeTruthy();
    expect(view.queryByTestId('aiThinkingLookCard-2')).toBeNull();

    expect(view.getByTestId('aiThinkingRevealSeal-0')).toBeTruthy();
    expect(view.getByTestId('aiThinkingRevealSeal-1')).toBeTruthy();
    expect(view.queryByTestId('aiThinkingRevealSeal-2')).toBeNull();

    const renderedSources = mockExpoImage.mock.calls.map(([p]) => p.source);
    expect(renderedSources).toEqual([
      {
        uri: 'https://cdn.shopify.com/s/files/shirt.jpg',
        headers: { Accept: 'image/jpeg' },
        cacheKey: 'aiw-native-jpeg-v2:https://cdn.shopify.com/s/files/shirt.jpg',
      },
      { uri: 'https://cdn.example.com/trousers.png' },
      {
        uri: 'https://cdn.allsaints.com/image/upload/f_auto/coat',
        headers: { Accept: 'image/jpeg' },
        cacheKey: 'aiw-native-jpeg-v2:https://cdn.allsaints.com/image/upload/f_auto/coat',
      },
      { uri: 'https://cdn.example.com/loafers.png' },
    ]);

    const threeOutfits: ResolvedOutfitPreview[] = [
      ...twoOutfits,
      {
        id: 'look-c',
        items: [{ id: 'c1', image: 'https://cdn.example.com/tee.png', slot: 'top' }],
      },
    ];
    view.rerender(
      <AIThinkingAnimation
        engine="stylist6cloud"
        nvidiaVisual
        resolvedOutfits={threeOutfits}
      />,
    );
    expect(view.getByTestId('aiThinkingLookCard-2')).toBeTruthy();
    expect(view.getByTestId('aiThinkingRevealSeal-2')).toBeTruthy();
  });

  it('uses faster Stylist 5 cadence (2600ms/5600ms), Rules Audit tab, and never shows surgical swap', () => {
    jest.useFakeTimers();

    const view = render(<AIThinkingAnimation engine="stylist5" nvidiaVisual />);

    expectNoExplanationCard(view);
    expect(view.getByText(en.aiThinking.atelierTab2Audit)).toBeTruthy();
    expect(view.queryByText(en.aiThinking.atelierTab2Visual)).toBeNull();

    // 2600ms -> Stage 2
    act(() => {
      jest.advanceTimersByTime(2600);
    });
    expectNoExplanationCard(view);
    expect(view.getByTestId('aiThinkingStage2')).toBeTruthy();
    expect(view.queryByTestId('aiThinkingSwapBadge')).toBeNull();

    // Even at 5599ms (inside Stage 2), swap badge never appears
    act(() => {
      jest.advanceTimersByTime(2999);
    });
    expect(view.queryByTestId('aiThinkingSwapBadge')).toBeNull();

    // 5600ms -> Stage 3
    act(() => {
      jest.advanceTimersByTime(1);
    });
    expectNoExplanationCard(view);
    expect(view.getByTestId('aiThinkingStage3')).toBeTruthy();
    expect(view.getByTestId('aiThinkingCuratedTray')).toBeTruthy();
  });

  it('disables continuous withRepeat loops across all stages and reveal when useReducedMotion() === true', () => {
    jest.useFakeTimers();
    mockUseReducedMotion.mockReturnValue(true);

    const view = render(<AIThinkingAnimation engine="stylist6cloud" nvidiaVisual />);

    act(() => {
      jest.advanceTimersByTime(11000);
    });
    expect(view.getByTestId('aiThinkingStage2')).toBeTruthy();

    act(() => {
      jest.advanceTimersByTime(14000);
    });
    expect(view.getByTestId('aiThinkingStage3')).toBeTruthy();

    view.rerender(
      <AIThinkingAnimation
        engine="stylist6cloud"
        nvidiaVisual
        resolvedOutfits={[
          {
            id: 'rm-1',
            items: [{ id: 'rm-item', image: 'https://cdn.example.com/tee.png', slot: 'top' }],
          },
        ]}
      />,
    );
    expect(view.getByTestId('aiThinkingReveal')).toBeTruthy();
    expect(mockWithRepeat).not.toHaveBeenCalled();
  });

  it('clears timers and cancels all shared animations on unmount with zero post-unmount updates', () => {
    jest.useFakeTimers();
    const errorSpy = jest.spyOn(console, 'error').mockImplementation(() => undefined);

    try {
      const view = render(<AIThinkingAnimation engine="stylist6cloud" nvidiaVisual />);

      // Advance into Stage 2 mid-transition so carriage + conveyor + scanner register animations too
      act(() => {
        jest.advanceTimersByTime(11000);
      });

      mockCancelAnimation.mockClear();
      view.unmount();

      expect(mockCancelAnimation).toHaveBeenCalled();

      act(() => {
        jest.advanceTimersByTime(35000);
      });

      expect(errorSpy).not.toHaveBeenCalled();
    } finally {
      errorSpy.mockRestore();
    }
  });
});
