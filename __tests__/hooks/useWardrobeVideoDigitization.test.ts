import React from 'react';
import { Alert, Platform } from 'react-native';
import { act, fireEvent, render, renderHook, waitFor } from '@testing-library/react-native';
import { authEvents } from '../../store/authEvents';
import {
  COLOR_HEX_MAP,
  findLikelyClosetDuplicate,
  mapToClosetCategory,
  resolveColorHex,
  resolveWardrobeItemCategory,
} from '../../src/features/wardrobe/wardrobeUtils';
import { useVideoAnalysis } from '../../src/features/wardrobe/useVideoAnalysis';
import { commitScanReview, acknowledgeSavedScanReviewItems } from '../../src/services/scanReviews';
import useUploadQueueStore, { flushUploadQueuePersistence, resetUploadQueueState } from '../../src/store/uploadQueueStore';

const mockDigitizeWardrobeFromVideo = jest.fn();
const mockAddItem = jest.fn();
const mockFlushWardrobePersistence = jest.fn();
let mockClosetItems: any[] = [];
const mockNavigate = jest.fn();
const mockGoBack = jest.fn();

jest.mock(
  '../../src/services/wardrobeVideoDigitizer',
  () => ({
    digitizeWardrobeFromVideo: (...args: any[]) => mockDigitizeWardrobeFromVideo(...args),
  }),
  { virtual: true }
);

jest.mock('../../src/services/scanReviews', () => ({
  commitScanReview: jest.fn(async (_owner: any, result: any, queueId?: string) => ({
    ...result,
    reviewId: '11111111-1111-4111-8111-111111111111',
    sourceQueueId: queueId,
    detectedItems: result.detectedItems.map((item: any, idx: number) => ({
      ...item,
      reviewItemId: `22222222-2222-4222-8222-${String(idx + 1).padStart(12, '0')}`,
    })),
  })),
  acknowledgeSavedScanReviewItems: jest.fn().mockResolvedValue(undefined),
  listScanReviews: jest.fn().mockResolvedValue([]),
  loadScanReview: jest.fn(),
  subscribeScanReviews: jest.fn(() => jest.fn()),
  findScanReviewBySource: jest.fn().mockResolvedValue(null),
}));

jest.mock('../../src/services/externalAIService', () => ({
  ExternalAIService: {
    classifyOnly: jest.fn(),
    processVideoFrames: jest.fn(),
    digitizeWardrobeFrames: jest.fn(),
  },
}));

jest.mock('../../src/services/videoFrameSampling', () => ({
  readVideoSampleTimes: jest.fn().mockResolvedValue([0, 1000, 2000]),
  readAccurateVideoFrames: jest.fn().mockResolvedValue([]),
  readWardrobeVideoFrames: jest.fn().mockResolvedValue([]),
}));

jest.mock('../../src/services/uploadQueueProcessor', () => ({
  __esModule: true,
  default: {
    setAnalysisHook: jest.fn(),
    initialize: jest.fn(),
    destroy: jest.fn(),
    processQueue: jest.fn().mockResolvedValue(undefined),
  },
}));

jest.mock('../../src/services/pendingScanMedia', () => ({
  stagePendingScanMedia: jest.fn(async (_owner: string, uri: string) => uri),
  resolvePendingScanMedia: jest.fn((uri: string) => uri),
  removePendingScanMedia: jest.fn().mockResolvedValue(undefined),
}));

jest.mock('../../store/auth', () => ({
  __esModule: true,
  default: Object.assign(
    (selector: any) =>
      selector({
        user: { id: 'owner-uuid-1111-4111-8111-111111111111', email: 'test@aiwardrobe.club', username: 'closet' },
        session: { user: { id: 'owner-uuid-1111-4111-8111-111111111111' }, access_token: 'tok' },
      }),
    {
      getState: () => ({
        user: { id: 'owner-uuid-1111-4111-8111-111111111111', email: 'test@aiwardrobe.club', username: 'closet' },
        session: { user: { id: 'owner-uuid-1111-4111-8111-111111111111' }, access_token: 'tok' },
      }),
    }
  ),
}));

jest.mock('../../store/wardrobeStore', () => ({
  __esModule: true,
  flushWardrobePersistence: () => mockFlushWardrobePersistence(),
  default: Object.assign(
    (selector: any) => selector({ items: mockClosetItems }),
    {
      getState: () => ({
        items: mockClosetItems,
        addItem: mockAddItem,
      }),
    }
  ),
}));

jest.mock('../../lib/supabase', () => ({
  supabase: {
    from: jest.fn(() => ({
      upsert: jest.fn().mockResolvedValue({ data: null, error: null }),
    })),
  },
}));

jest.mock('@react-navigation/native', () => ({
  useRoute: () => ({ params: {} }),
  useNavigation: () => ({ navigate: mockNavigate, goBack: mockGoBack, isFocused: () => true }),
}));

jest.mock('../../hooks/useAppNavigation', () => ({
  useAppNavigation: () => ({ navigate: mockNavigate, goBack: mockGoBack, isFocused: () => true }),
}));

jest.mock('react-i18next', () => ({
  useTranslation: () => ({
    t: (key: string, opts?: Record<string, any>) => {
      let text = opts?.defaultValue || key;
      if (opts) {
        for (const [k, v] of Object.entries(opts)) {
          if (k !== 'defaultValue') text = text.replace(`{{${k}}}`, String(v));
        }
      }
      return text;
    },
  }),
}));

jest.mock('expo-blur', () => ({
  BlurView: jest.requireActual('react-native').View,
}));

jest.mock('expo-linear-gradient', () => ({
  LinearGradient: jest.requireActual('react-native').View,
}));

jest.mock('react-native-safe-area-context', () => ({
  SafeAreaView: jest.requireActual('react-native').View,
}));

jest.mock('@expo/vector-icons', () => {
  const mockReact = require('react');
  const { Text } = require('react-native');
  const MockIcon = ({ name, ...rest }: any) => mockReact.createElement(Text, rest, name);
  return { __esModule: true, Ionicons: MockIcon, default: MockIcon };
});

jest.mock('@expo/vector-icons/Ionicons', () => {
  const mockReact = require('react');
  const { Text } = require('react-native');
  return ({ name, ...rest }: any) => mockReact.createElement(Text, rest, name);
});

jest.mock('react-native-reanimated', () => {
  const { View, Text } = require('react-native');
  const transition = { delay: () => transition, duration: () => transition, springify: () => transition, damping: () => transition };
  return {
    __esModule: true,
    default: {
      View,
      Text,
      createAnimatedComponent: (comp: any) => comp,
    },
    useSharedValue: (init: any) => ({ value: init }),
    useAnimatedStyle: (fn: () => any) => fn(),
    withRepeat: (v: any) => v,
    withSequence: (...args: any[]) => args[0],
    withTiming: (v: any) => v,
    Easing: { linear: jest.fn(), inOut: () => jest.fn(), sin: jest.fn() },
    cancelAnimation: jest.fn(),
    FadeIn: transition,
    FadeInDown: transition,
    FadeInUp: transition,
  };
});

jest.mock('../../components/ui/ScaledText', () => ({
  ScaledText: jest.requireActual('react-native').Text,
}));

jest.mock('../../components/wardrobe/PendingScanQueue', () => ({
  PendingScanQueue: () => null,
}));

jest.mock('../../src/components/CorrectionModal', () => {
  const mockReact = require('react');
  const { TouchableOpacity, Text } = require('react-native');
  return ({ visible, onCorrected, onClose }: any) =>
    visible
      ? mockReact.createElement(
          TouchableOpacity,
          { testID: 'mock-correction-confirm', onPress: () => { onCorrected?.('blazer'); onClose?.(); } },
          mockReact.createElement(Text, null, 'Apply Correction')
        )
      : null;
});

jest.mock('../../src/components/MediaImage', () => ({
  Image: jest.requireActual('react-native').Image,
}));

import WardrobeVideoScreen from '../../screens/WardrobeVideoScreen';

const OWNER_ID = 'owner-uuid-1111-4111-8111-111111111111';
const platformDescriptor = Object.getOwnPropertyDescriptor(Platform, 'OS')!;

const makeDigitizedItems = (count = 4) =>
  Array.from({ length: count }, (_, idx) => {
    const variants = [
      {
        trackId: 1,
        category: 'blazer',
        section: 'outerwear',
        specificType: 'wool blazer',
        color: 'navy',
        colorHex: '#1B2A4A',
        pattern: 'solid',
        material: 'wool',
        style: 'formal',
        description: 'Navy wool blazer',
        confidence: 0.94,
        bbox: [0.05, 0.1, 0.25, 0.6],
        frameImage: 'data:image/jpeg;base64,BLAZER_CROP',
        cropDataUrl: 'data:image/jpeg;base64,BLAZER_CROP',
        cutoutImage: 'data:image/png;base64,BLAZER_CUTOUT',
        framesDetected: 6,
        firstSeenMs: 500,
        lastSeenMs: 2500,
        frameIndices: [1, 2, 3, 4, 5, 6],
        detectionSources: ['alicevision'],
      },
      {
        trackId: 2,
        category: 'chinos',
        section: 'bottoms',
        specificType: 'chinos',
        color: 'beige',
        colorHex: '#C7B299',
        pattern: 'solid',
        material: 'cotton',
        style: 'casual',
        description: 'Beige cotton chinos',
        confidence: 0.91,
        bbox: [0.35, 0.2, 0.2, 0.65],
        frameImage: 'data:image/jpeg;base64,CHINOS_CROP',
        cropDataUrl: 'data:image/jpeg;base64,CHINOS_CROP',
        cutoutImage: 'data:image/png;base64,CHINOS_CUTOUT',
        framesDetected: 4,
        firstSeenMs: 1200,
        lastSeenMs: 2800,
        frameIndices: [2, 3, 4, 5],
        detectionSources: ['alicevision'],
      },
      {
        trackId: 3,
        category: 'sneakers',
        section: 'shoes',
        specificType: 'leather sneakers',
        color: 'white',
        colorHex: '#FFFFFF',
        pattern: 'solid',
        material: 'leather',
        style: 'casual',
        description: 'White leather sneakers',
        confidence: 0.88,
        bbox: [0.6, 0.7, 0.2, 0.2],
        frameImage: 'data:image/jpeg;base64,SNEAKERS_CROP',
        cropDataUrl: 'data:image/jpeg;base64,SNEAKERS_CROP',
        framesDetected: 3,
        firstSeenMs: 3000,
        lastSeenMs: 4200,
        frameIndices: [6, 7, 8],
        detectionSources: ['edge-ai'],
      },
      {
        trackId: 4,
        category: 'shirt',
        section: 'tops',
        specificType: 'striped dress shirt',
        color: 'blue',
        colorHex: '#007AFF',
        pattern: 'striped',
        material: 'linen',
        style: 'smart casual',
        description: 'Blue striped linen shirt',
        confidence: 0.92,
        bbox: [0.2, 0.1, 0.25, 0.5],
        frameImage: 'data:image/jpeg;base64,SHIRT_CROP',
        cropDataUrl: 'data:image/jpeg;base64,SHIRT_CROP',
        cutoutImage: 'data:image/png;base64,SHIRT_CUTOUT',
        framesDetected: 5,
        firstSeenMs: 4500,
        lastSeenMs: 6500,
        frameIndices: [9, 10, 11, 12, 13],
        detectionSources: ['edge-ai'],
      },
    ];
    const base = variants[idx % variants.length];
    return {
      ...base,
      trackId: idx + 1,
      description: idx < variants.length ? base.description : `${base.description} #${idx + 1}`,
    };
  });

function deferred<T = any>() {
  let resolve!: (value: T) => void;
  let reject!: (err: Error) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

beforeEach(async () => {
  jest.clearAllMocks();
  mockDigitizeWardrobeFromVideo.mockReset();
  mockClosetItems = [];
  mockAddItem.mockReset().mockResolvedValue(undefined);
  mockFlushWardrobePersistence.mockReset().mockResolvedValue(undefined);
  authEvents.emitLogin(OWNER_ID);
  resetUploadQueueState();
  await flushUploadQueuePersistence();
  Object.defineProperty(Platform, 'OS', { configurable: true, value: 'ios' });
});

afterEach(() => {
  Object.defineProperty(Platform, 'OS', platformDescriptor);
  jest.restoreAllMocks();
});

describe('wardrobeUtils color & category & duplicate helpers', () => {
  it('resolves all 16 canonical color names and preserves valid explicit hexes', () => {
    expect(Object.keys(COLOR_HEX_MAP)).toHaveLength(16);
    for (const [colorName, expectedHex] of Object.entries(COLOR_HEX_MAP)) {
      expect(resolveColorHex(colorName)).toBe(expectedHex);
    }
    expect(resolveColorHex('blue', '#1e3a8a')).toBe('#1E3A8A');
    expect(resolveColorHex('white', '#fff')).toBe('#FFFFFF');
    expect(resolveColorHex('navy blue', 'invalid-hex')).toBe('#1B2A4A');
    expect(resolveColorHex('olive green')).toBe('#34C759');
    expect(resolveColorHex('')).toBe(COLOR_HEX_MAP.grey);
  });

  it('maps garments and sections to closet filter buckets accurately', () => {
    expect(mapToClosetCategory('t-shirt', 'tops')).toBe('tops');
    expect(mapToClosetCategory('wool blazer', 'outerwear')).toBe('tops');
    expect(mapToClosetCategory('maxi dress', 'dresses')).toBe('tops');
    expect(mapToClosetCategory('chinos', 'bottoms')).toBe('bottoms');
    expect(mapToClosetCategory('dress pants')).toBe('bottoms');
    expect(mapToClosetCategory('dress shoes')).toBe('shoes');
    expect(mapToClosetCategory('leather tote', 'accessories')).toBe('accessories');
    expect(mapToClosetCategory('custom item', 'bottoms')).toBe('bottoms');

    // Canonical singular DB categories preserve outerwear and dress for Stylist 6
    expect(resolveWardrobeItemCategory('t-shirt', 'tops')).toBe('top');
    expect(resolveWardrobeItemCategory('striped dress shirt', 'tops')).toBe('top');
    expect(resolveWardrobeItemCategory('wool blazer', 'outerwear')).toBe('outerwear');
    expect(resolveWardrobeItemCategory('maxi dress', 'dresses')).toBe('dress');
    expect(resolveWardrobeItemCategory('chinos', 'bottoms')).toBe('bottom');
    expect(resolveWardrobeItemCategory('dress pants', 'bottoms')).toBe('bottom');
    expect(resolveWardrobeItemCategory('dress shoes', 'shoes')).toBe('shoes');
    expect(resolveWardrobeItemCategory('leather tote', 'accessories')).toBe('accessory');
    expect(resolveWardrobeItemCategory('custom item', 'outerwear')).toBe('outerwear');
    expect(resolveWardrobeItemCategory('custom item', 'dresses')).toBe('dress');
  });

  it('detects likely duplicates in closet without false positives', () => {
    const existing = [
      { id: 'c1', category: 'top', subCategory: 'wool blazer', primaryColor: 'navy', material: 'wool', name: 'Navy Wool Blazer' },
      { id: 'c2', category: 'shoes', subCategory: 'sneakers', primaryColor: 'white', name: 'White Sneakers' },
    ];
    expect(findLikelyClosetDuplicate({ itemType: 'blazer', specificType: 'wool blazer', section: 'outerwear', color: 'navy' }, existing)?.id).toBe('c1');
    expect(findLikelyClosetDuplicate({ itemType: 'blazer', specificType: 'wool blazer', section: 'outerwear', color: 'beige' }, existing)).toBeNull();
    expect(findLikelyClosetDuplicate({ itemType: 'shirt', specificType: 'oxford shirt', section: 'tops', color: 'white' }, existing)).toBeNull();
  });
});

describe('useVideoAnalysis full-video wardrobe digitization', () => {
  it('digitizes a 15-item wardrobe walkthrough, surfaces stage progress, maps all metadata, and commits scan review', async () => {
    const items = makeDigitizedItems(15);
    mockDigitizeWardrobeFromVideo.mockImplementationOnce(async (_uri: string, opts: any) => {
      opts.onProgress({ stage: 'sampling', message: 'Sampling 18 closet frames…', done: 18, total: 18, progress: 0.2 });
      opts.onProgress({ stage: 'analyzing', message: 'Detecting garments (6/12)…', done: 6, total: 12, progress: 0.65 });
      opts.onProgress({ stage: 'deduplicating', message: 'Merging revisited items…', done: 1, total: 1, progress: 0.9 });
      return {
        items,
        stats: {
          framesSampled: 18,
          keyframesAnalyzed: 12,
          rawDetections: 29,
          duplicatesMerged: 14,
          source: 'alicevision',
          processingTimeMs: 4200,
        },
      };
    });

    const { result } = renderHook(() => useVideoAnalysis());
    let ok = false;
    await act(async () => {
      ok = await result.current.analyzeVideo('file:///closet.mp4', { queueId: 'queue-full-15' });
    });

    expect(ok).toBe(true);
    expect(mockDigitizeWardrobeFromVideo).toHaveBeenCalledWith(
      'file:///closet.mp4',
      expect.objectContaining({
        signal: expect.any(Object),
        isCurrent: expect.any(Function),
        onProgress: expect.any(Function),
      })
    );
    expect(commitScanReview).toHaveBeenCalledWith(
      OWNER_ID,
      expect.objectContaining({
        digitizationStats: expect.objectContaining({
          framesSampled: 18,
          keyframesAnalyzed: 12,
          rawDetections: 29,
          duplicatesMerged: 14,
        }),
      }),
      'queue-full-15'
    );
    expect(result.current.results?.detectedItems).toHaveLength(15);
    expect(result.current.results?.detectedItems[0]).toMatchObject({
      itemType: 'blazer',
      specificType: 'wool blazer',
      section: 'outerwear',
      position: 'upper',
      color: 'navy',
      colorHex: '#1B2A4A',
      pattern: 'solid',
      trackId: 1,
      framesDetected: 6,
      firstSeenMs: 500,
      lastSeenMs: 2500,
      bbox: [0.05, 0.1, 0.25, 0.6],
      cutoutImage: 'data:image/png;base64,BLAZER_CUTOUT',
      frameImage: 'data:image/jpeg;base64,BLAZER_CROP',
    });
    expect(result.current.results?.digitizationStats).toMatchObject({
      framesSampled: 18,
      keyframesAnalyzed: 12,
      rawDetections: 29,
      duplicatesMerged: 14,
    });
    expect(result.current.analyzing).toBe(false);
    expect(result.current.progress).toBe('');
  });

  it('skips commitScanReview on Web while returning digitized items and stats', async () => {
    Object.defineProperty(Platform, 'OS', { configurable: true, value: 'web' });
    mockDigitizeWardrobeFromVideo.mockResolvedValueOnce({
      items: makeDigitizedItems(3),
      stats: { framesSampled: 8, keyframesAnalyzed: 5, rawDetections: 6, duplicatesMerged: 3, source: 'edge-ai', processingTimeMs: 2000 },
    });

    const { result } = renderHook(() => useVideoAnalysis());
    await act(async () => {
      expect(await result.current.analyzeVideo('blob:http://localhost/closet-123')).toBe(true);
    });
    expect(commitScanReview).not.toHaveBeenCalled();
    expect(result.current.results?.detectedItems).toHaveLength(3);
    expect(result.current.results?.digitizationStats?.duplicatesMerged).toBe(3);
  });

  it('ignores stale digitization results and progress after reset or account change', async () => {
    const pending = deferred();
    let capturedIsCurrent!: () => boolean;
    let capturedOnProgress!: (p: any) => void;
    mockDigitizeWardrobeFromVideo.mockImplementationOnce((_uri: string, opts: any) => {
      capturedIsCurrent = opts.isCurrent;
      capturedOnProgress = opts.onProgress;
      return pending.promise;
    });

    const { result } = renderHook(() => useVideoAnalysis());
    let req!: Promise<boolean>;
    act(() => {
      req = result.current.analyzeVideo('file:///old-closet.mp4');
    });
    expect(capturedIsCurrent()).toBe(true);

    act(() => {
      authEvents.emitLogin('22222222-2222-4222-8222-222222222222');
    });
    expect(capturedIsCurrent()).toBe(false);

    await act(async () => {
      capturedOnProgress({ stage: 'analyzing', message: 'Stale progress', done: 1, total: 2, progress: 0.5 });
      pending.resolve({
        items: makeDigitizedItems(2),
        stats: { framesSampled: 4, keyframesAnalyzed: 2, rawDetections: 2, duplicatesMerged: 0 },
      });
      expect(await req).toBe(false);
    });

    expect(result.current.results).toBeNull();
    expect(result.current.progress).toBe('');
    expect(commitScanReview).not.toHaveBeenCalled();
  });

  it('queues video offline on network timeout when request is still active', async () => {
    const alertSpy = jest.spyOn(Alert, 'alert').mockImplementation(() => undefined);
    const errorSpy = jest.spyOn(console, 'error').mockImplementation(() => undefined);
    mockDigitizeWardrobeFromVideo.mockRejectedValueOnce(new Error('Network request timeout'));

    const { result } = renderHook(() => useVideoAnalysis());
    await act(async () => {
      expect(await result.current.analyzeVideo('file:///offline-closet.mp4')).toBe(false);
    });
    errorSpy.mockRestore();

    expect(useUploadQueueStore.getState().pendingUploads).toHaveLength(1);
    expect(useUploadQueueStore.getState().pendingUploads[0]).toMatchObject({
      ownerId: OWNER_ID,
      uri: 'file:///offline-closet.mp4',
      type: 'video',
    });
    expect(alertSpy).toHaveBeenCalledWith('videoAnalysis.savedOffline', 'videoAnalysis.savedOfflineVideo');
  });

  it('alerts appropriately when video yields 0 sampled frames or 0 detected items', async () => {
    const alertSpy = jest.spyOn(Alert, 'alert').mockImplementation(() => undefined);
    mockDigitizeWardrobeFromVideo.mockResolvedValueOnce({
      items: [],
      stats: { framesSampled: 0, keyframesAnalyzed: 0, rawDetections: 0, duplicatesMerged: 0 },
    });

    const { result } = renderHook(() => useVideoAnalysis());
    await act(async () => {
      expect(await result.current.analyzeVideo('file:///empty.mp4')).toBe(false);
    });
    expect(alertSpy).toHaveBeenCalledWith(
      'videoAnalysis.videoProcessingLimited',
      'videoAnalysis.videoProcessingLimitedMessage',
      expect.any(Array)
    );

    mockDigitizeWardrobeFromVideo.mockResolvedValueOnce({
      items: [],
      stats: { framesSampled: 10, keyframesAnalyzed: 5, rawDetections: 0, duplicatesMerged: 0 },
    });
    await act(async () => {
      expect(await result.current.analyzeVideo('file:///blank-wall.mp4')).toBe(false);
    });
    expect(alertSpy).toHaveBeenCalledWith('videoAnalysis.noClothingFound', 'videoAnalysis.noClothingFoundVideo');
  });
});

describe('WardrobeVideoScreen whole-wardrobe review UI & web picking & saveToWardrobe', () => {
  it('enables web video picking, revokes object URL cleanly, flags closet duplicates, filters categories, and saves only selected items with real colorHex & pattern', async () => {
    Object.defineProperty(Platform, 'OS', { configurable: true, value: 'web' });

    // Pre-existing closet item matching item #1 (navy wool blazer) -> flagged as likely duplicate & unselected by default
    mockClosetItems = [
      {
        id: 'existing-blazer-1',
        category: 'top',
        subCategory: 'wool blazer',
        primaryColor: 'navy',
        material: 'wool',
        name: 'Navy Wool Blazer',
      },
    ];

    mockDigitizeWardrobeFromVideo.mockResolvedValueOnce({
      items: makeDigitizedItems(4),
      stats: {
        framesSampled: 14,
        keyframesAnalyzed: 8,
        rawDetections: 11,
        duplicatesMerged: 7,
        source: 'alicevision',
        processingTimeMs: 3100,
      },
    });

    const createdInputs: any[] = [];
    const mockCreateObjectURL = jest.fn((_obj?: unknown) => 'blob:http://localhost/walkthrough-mp4');
    const mockRevokeObjectURL = jest.fn((_url?: string) => undefined);
    (global as any).URL = {
      ...(global as any).URL,
      createObjectURL: mockCreateObjectURL,
      revokeObjectURL: mockRevokeObjectURL,
    };
    (global as any).document = {
      createElement: jest.fn(() => {
        const el: any = { click: jest.fn() };
        createdInputs.push(el);
        return el;
      }),
    };

    const alertSpy = jest.spyOn(Alert, 'alert').mockImplementation(() => undefined);
    const screen = render(React.createElement(WardrobeVideoScreen));

    // Trigger web file picker (pickVideo awaits requestPermissions before invoking pickVideoWeb)
    await act(async () => {
      fireEvent.press(screen.getByText('wardrobeVideo.selectGallery'));
    });
    expect(createdInputs).toHaveLength(1);
    const input = createdInputs[0];
    expect(input.accept).toBe('image/*,video/*');
    expect(input.click).toHaveBeenCalledTimes(1);

    // Simulate selecting an MP4 video file on Web
    const fakeVideoFile = { name: 'closet.mp4', type: 'video/mp4', size: 1024000 };
    await act(async () => {
      await input.onchange({ target: { files: [fakeVideoFile] } });
    });

    expect(mockCreateObjectURL).toHaveBeenCalledWith(fakeVideoFile);
    expect(mockDigitizeWardrobeFromVideo).toHaveBeenCalledWith(
      'blob:http://localhost/walkthrough-mp4',
      expect.any(Object)
    );
    expect(mockRevokeObjectURL).toHaveBeenCalledWith('blob:http://localhost/walkthrough-mp4');

    // Summary stats banner renders unique items (4), duplicates merged (7), keyframes (8)
    await waitFor(() => expect(screen.getByText('Unique Items')).toBeTruthy());
    expect(screen.getByText('4')).toBeTruthy();
    expect(screen.getByText('7')).toBeTruthy();
    expect(screen.getByText('8')).toBeTruthy();

    // Duplicate warning badge & frame sighting pills rendered
    expect(screen.getByText('Similar in closet')).toBeTruthy();
    expect(screen.getByText('Seen in 6 frames')).toBeTruthy();
    expect(screen.getByText('Seen in 5 frames')).toBeTruthy();

    // 3 non-duplicate items selected by default (blazer flagged as duplicate -> unchecked)
    expect(screen.getByText('Save Selected (3)')).toBeTruthy();

    // Category filter pill filtering works
    fireEvent.press(screen.getByText('Bottoms (1)'));
    expect(screen.getByText('chinos')).toBeTruthy();
    expect(screen.queryByText('leather sneakers')).toBeNull();
    fireEvent.press(screen.getByText('All (4)'));
    expect(screen.getByText('leather sneakers')).toBeTruthy();

    // Cutout / Crop toggle works
    fireEvent.press(screen.getByText('Crop'));
    fireEvent.press(screen.getByText('Cutout'));

    // Save selected 3 items
    await act(async () => {
      fireEvent.press(screen.getByText('Save Selected (3)'));
    });

    expect(mockAddItem).toHaveBeenCalledTimes(3);
    // Chinos (item #2): real colorHex #C7B299, cutoutImage preferred, subCategory preserved, canonical DB category
    expect(mockAddItem.mock.calls[0][0]).toMatchObject({
      userId: OWNER_ID,
      imageUrl: 'data:image/png;base64,CHINOS_CUTOUT',
      category: 'bottom',
      subCategory: 'chinos',
      primaryColor: 'beige',
      colorHex: '#C7B299',
      pattern: 'solid',
    });
    // Sneakers (item #3): no cutoutImage -> falls back to frameImage, colorHex #FFFFFF (never #000000!)
    expect(mockAddItem.mock.calls[1][0]).toMatchObject({
      userId: OWNER_ID,
      imageUrl: 'data:image/jpeg;base64,SNEAKERS_CROP',
      category: 'shoes',
      subCategory: 'leather sneakers',
      primaryColor: 'white',
      colorHex: '#FFFFFF',
      pattern: 'solid',
    });
    // Striped shirt (item #4): pattern preserved as 'striped', colorHex #007AFF, cutout preferred
    expect(mockAddItem.mock.calls[2][0]).toMatchObject({
      userId: OWNER_ID,
      imageUrl: 'data:image/png;base64,SHIRT_CUTOUT',
      category: 'top',
      subCategory: 'striped dress shirt',
      primaryColor: 'blue',
      colorHex: '#007AFF',
      pattern: 'striped',
    });
    expect(mockFlushWardrobePersistence).toHaveBeenCalledTimes(1);
    expect(alertSpy).toHaveBeenCalledWith(
      'wardrobeVideo.savedLocally',
      'wardrobeVideo.itemsSaved',
      expect.any(Array)
    );
  });

  it('acknowledges saved scan review item IDs when results.reviewId exists on native', async () => {
    Object.defineProperty(Platform, 'OS', { configurable: true, value: 'ios' });
    const mockDigitized = makeDigitizedItems(2);
    mockDigitizeWardrobeFromVideo.mockResolvedValueOnce({
      items: mockDigitized,
      stats: { framesSampled: 10, keyframesAnalyzed: 6, rawDetections: 4, duplicatesMerged: 2, source: 'alicevision', processingTimeMs: 1800 },
    });

    // Render screen, trigger native analysis via route or pick? Even cleaner: mock ImagePicker or render with videoUri via route?
    // Wait: let's test via Select All + Save Selected after triggering ImagePicker
    const ImagePicker = require('expo-image-picker');
    jest.spyOn(ImagePicker, 'requestMediaLibraryPermissionsAsync').mockResolvedValueOnce({ status: 'granted' });
    jest.spyOn(ImagePicker, 'launchImageLibraryAsync').mockResolvedValueOnce({
      canceled: false,
      assets: [{ uri: 'file:///closet-walkthrough.mp4', mimeType: 'video/mp4', type: 'video', duration: 18000 }],
    });

    jest.spyOn(Alert, 'alert').mockImplementation(() => undefined);
    const screen = render(React.createElement(WardrobeVideoScreen));

    await act(async () => {
      fireEvent.press(screen.getByText('wardrobeVideo.selectGallery'));
    });

    await waitFor(() => expect(screen.getByText('Save Selected (2)')).toBeTruthy());

    // Toggle Deselect All -> 0, then Select All -> 2, then uncheck/recheck single item checkbox, and test quick edit
    fireEvent.press(screen.getByText('Deselect All'));
    expect(screen.getByText('Save Selected (0)')).toBeTruthy();
    fireEvent.press(screen.getByText('Select All'));
    expect(screen.getByText('Save Selected (2)')).toBeTruthy();

    fireEvent.press(screen.getByLabelText('Select item chinos'));
    expect(screen.getByText('Save Selected (1)')).toBeTruthy();
    fireEvent.press(screen.getByLabelText('Select item chinos'));
    expect(screen.getByText('Save Selected (2)')).toBeTruthy();

    const quickEditButtons = screen.getAllByLabelText('Quick edit category');
    fireEvent.press(quickEditButtons[1]);
    fireEvent.press(screen.getByTestId('mock-correction-confirm'));
    expect(screen.getByText('Tops (2)')).toBeTruthy();

    await act(async () => {
      fireEvent.press(screen.getByText('Save Selected (2)'));
    });

    expect(mockAddItem).toHaveBeenCalledTimes(2);
    expect(mockAddItem.mock.calls[1][0]).toMatchObject({
      category: 'outerwear',
      subCategory: 'blazer',
    });
    expect(mockAddItem.mock.calls[0][1]).toEqual({ idempotencyId: '22222222-2222-4222-8222-000000000001' });
    expect(mockAddItem.mock.calls[1][1]).toEqual({ idempotencyId: '22222222-2222-4222-8222-000000000002' });
    expect(mockFlushWardrobePersistence).toHaveBeenCalledTimes(1);
    expect(acknowledgeSavedScanReviewItems).toHaveBeenCalledWith(OWNER_ID, [
      '22222222-2222-4222-8222-000000000001',
      '22222222-2222-4222-8222-000000000002',
    ]);
  });

  it('surfaces friendly message on 403 feature_limit_reached without queueing offline', async () => {
    const alertSpy = jest.spyOn(Alert, 'alert').mockImplementation(() => undefined);
    const errorSpy = jest.spyOn(console, 'error').mockImplementation(() => undefined);
    mockDigitizeWardrobeFromVideo.mockRejectedValueOnce(
      Object.assign(new Error('feature_limit_reached'), { code: 'feature_limit_reached', status: 403 })
    );

    const { result } = renderHook(() => useVideoAnalysis());
    await act(async () => {
      expect(await result.current.analyzeVideo('file:///quota-closet.mp4')).toBe(false);
    });
    errorSpy.mockRestore();

    expect(useUploadQueueStore.getState().pendingUploads).toHaveLength(0);
    expect(alertSpy).toHaveBeenCalledWith(
      'videoAnalysis.analysisFailed',
      expect.stringContaining('Daily wardrobe scan limit reached')
    );
  });

  it('allows iOS limited photo library access, detects .mov videos by extension, ignores user cancel without alerting, and respects Crop preview toggle on save', async () => {
    Object.defineProperty(Platform, 'OS', { configurable: true, value: 'ios' });
    const ImagePicker = require('expo-image-picker');
    const alertSpy = jest.spyOn(Alert, 'alert').mockImplementation(() => undefined);

    // 1. Limited access + canceled picker -> no alert shown
    jest
      .spyOn(ImagePicker, 'requestMediaLibraryPermissionsAsync')
      .mockResolvedValueOnce({ status: 'undetermined', accessPrivileges: 'limited' });
    const launchPickerSpy = jest
      .spyOn(ImagePicker, 'launchImageLibraryAsync')
      .mockResolvedValueOnce({ canceled: true, assets: null });

    const screen = render(React.createElement(WardrobeVideoScreen));
    await act(async () => {
      fireEvent.press(screen.getByText('wardrobeVideo.selectGallery'));
    });
    expect(launchPickerSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        mediaTypes: ['images', 'videos'],
        shouldDownloadFromNetwork: true,
      })
    );
    expect(alertSpy).not.toHaveBeenCalled();

    // 2. .mov asset missing mimeType and duration -> still routed to analyzeVideo; toggle Crop -> saves frameImage
    mockDigitizeWardrobeFromVideo.mockResolvedValueOnce({
      items: makeDigitizedItems(1),
      stats: { framesSampled: 6, keyframesAnalyzed: 4, rawDetections: 2, duplicatesMerged: 1, source: 'edge-ai', processingTimeMs: 1200 },
    });
    jest
      .spyOn(ImagePicker, 'requestMediaLibraryPermissionsAsync')
      .mockResolvedValueOnce({ status: 'granted', accessPrivileges: 'limited' });
    jest
      .spyOn(ImagePicker, 'launchImageLibraryAsync')
      .mockResolvedValueOnce({
        canceled: false,
        assets: [{ uri: 'file:///tmp/IMG_1234.MOV', fileName: 'IMG_1234.MOV', mimeType: null, duration: null, type: undefined }],
      });

    await act(async () => {
      fireEvent.press(screen.getByText('wardrobeVideo.selectGallery'));
    });
    await waitFor(() => expect(screen.getByText('Save Selected (1)')).toBeTruthy());

    // Switch preview toggle to Crop before saving
    fireEvent.press(screen.getByText('Crop'));
    await act(async () => {
      fireEvent.press(screen.getByText('Save Selected (1)'));
    });

    expect(mockAddItem).toHaveBeenCalledTimes(1);
    expect(mockAddItem.mock.calls[0][0].imageUrl).toBe('data:image/jpeg;base64,BLAZER_CROP');
  });
});
