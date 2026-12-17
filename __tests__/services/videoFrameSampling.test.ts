import { Platform } from 'react-native';
import * as FileSystem from 'expo-file-system/legacy';
import { ImageManipulator } from 'expo-image-manipulator';
import { createVideoPlayer } from 'expo-video';
import {
  readVideoSampleTimes,
  videoSampleTimes,
  readAccurateVideoFrames,
  wardrobeVideoSampleTimes,
  readWardrobeVideoFrames,
} from '../../src/services/videoFrameSampling';
jest.mock('expo-video', () => ({ createVideoPlayer: jest.fn() }));
jest.mock('expo-file-system/legacy',()=>({deleteAsync:jest.fn().mockResolvedValue(undefined)}));
jest.mock('expo-image-manipulator',()=>({ImageManipulator:{manipulate:jest.fn()},SaveFormat:{JPEG:'jpeg'}}));
const platformOsDescriptor = Object.getOwnPropertyDescriptor(Platform, 'OS')!;
function fixture() {
  const events: Record<string, (value: any) => void> = {};
  const removals: jest.Mock[] = [];
  const player = {
    duration: 0,
    generateThumbnailsAsync: jest.fn(),
    addListener: jest.fn((name: string, listener: (value: any) => void) => {
      events[name] = listener; const remove = jest.fn(); removals.push(remove); return { remove };
    }),
    replaceAsync: jest.fn().mockResolvedValue(undefined), release: jest.fn(),
  };
  (createVideoPlayer as jest.Mock).mockReturnValueOnce(player);
  return { player, events, removals };
}
beforeEach(() => {
  jest.clearAllMocks();
  Object.defineProperty(Platform, 'OS', { configurable: true, value: 'ios' });
});
afterEach(() => {
  Object.defineProperty(Platform, 'OS', platformOsDescriptor);
  jest.useRealTimers();
  jest.restoreAllMocks();
});
it.each([
  [30, [3000, 15000, 27000]], [120, [12000, 60000, 108000]],
  [1, [100, 500, 900]], [0.001, [0]],
])('samples across a %ss clip rather than just its first two seconds', (duration, expected) => {
  expect(videoSampleTimes(duration as number)).toEqual(expected);
});
it.each([0, -1, NaN, Infinity])('rejects unavailable duration %s', duration => {
  expect(() => videoSampleTimes(duration)).toThrow();
});
it('loads metadata asynchronously and always releases the temporary player and listeners', async () => {
  const { player, events, removals } = fixture();
  const pending = readVideoSampleTimes('file:///managed/clip.mp4');
  expect(createVideoPlayer).toHaveBeenCalledWith(null);
  expect(player.replaceAsync).toHaveBeenCalledWith('file:///managed/clip.mp4');
  events.sourceLoad({ videoSource: { uri:'file:///fixture.mp4' }, duration: 30 });
  expect(await pending).toEqual([3000,15000,27000]);
  expect(player.release).toHaveBeenCalledTimes(1);
  removals.forEach(remove => expect(remove).toHaveBeenCalledTimes(1));
});
it('a restored queue URI is reread instead of using duration from an old container', async () => {
  const first = fixture(); const firstRead = readVideoSampleTimes('file:///old/clip.mp4');
  first.events.sourceLoad({ videoSource: { uri:'file:///fixture.mp4' }, duration:10 }); await firstRead;
  const restored = fixture(); const nextRead = readVideoSampleTimes('file:///new/clip.mp4');
  restored.events.sourceLoad({ videoSource: { uri:'file:///fixture.mp4' }, duration:60 });
  expect(await nextRead).toEqual([6000,30000,54000]);
  expect(restored.player.replaceAsync).toHaveBeenCalledWith('file:///new/clip.mp4');
});
it.each(['load', 'status', 'invalid', 'abort', 'timeout'])('cleans up after metadata %s failure', async mode => {
  jest.useFakeTimers();
  const { player, events, removals } = fixture();
  if (mode === 'load') player.replaceAsync.mockRejectedValueOnce(new Error('native failure'));
  const controller = new AbortController();
  const pending = readVideoSampleTimes('file:///bad.mp4', controller.signal);
  const rejected = expect(pending).rejects.toThrow();
  if (mode === 'status') events.statusChange({ status:'error' });
  if (mode === 'invalid') events.sourceLoad({ videoSource: { uri:'file:///fixture.mp4' }, duration:0 });
  if (mode === 'abort') controller.abort();
  if (mode === 'timeout') await jest.advanceTimersByTimeAsync(10000);
  await rejected;
  expect(player.release).toHaveBeenCalledTimes(1);
  removals.forEach(remove => expect(remove).toHaveBeenCalledTimes(1));
  expect(jest.getTimerCount()).toBe(0);
});
it('an already cancelled request does not create a player', async () => {
  const controller = new AbortController(); controller.abort();
  await expect(readVideoSampleTimes('file:///clip.mp4', controller.signal)).rejects.toMatchObject({ name:'AbortError' });
  expect(createVideoPlayer).not.toHaveBeenCalled();
});

it('ignores metadata emitted for the initial empty source', async () => {
  const { events } = fixture(); const pending = readVideoSampleTimes('file:///clip.mp4');
  events.sourceLoad({ videoSource:null, duration:0 });
  events.sourceLoad({ videoSource:{uri:'file:///clip.mp4'}, duration:10 });
  expect(await pending).toEqual([1000,5000,9000]);
});

it('late native load completion cannot access an already released player', async () => {
  const { player } = fixture();
  let complete!: () => void;
  player.replaceAsync.mockReturnValueOnce(new Promise<void>(resolve => { complete = resolve; }));
  const readDuration = jest.fn(() => { throw new Error('released native object'); });
  Object.defineProperty(player, 'duration', { get:readDuration });
  const controller = new AbortController();
  const pending = readVideoSampleTimes('file:///clip.mp4', controller.signal);
  controller.abort(); await expect(pending).rejects.toThrow();
  complete(); await Promise.resolve();
  expect(readDuration).not.toHaveBeenCalled();
});

it('the exact-frame API uses seconds and encodes each native image while cleaning resources', async () => {
  const {player,events}=fixture();
  const thumbnails=[0,1,2].map(()=>({release:jest.fn()}));
  player.generateThumbnailsAsync.mockResolvedValue(thumbnails);
  const image={saveAsync:jest.fn().mockResolvedValue({uri:'file:///encoded.jpg',base64:'encoded'}),release:jest.fn()};
  const context={renderAsync:jest.fn().mockResolvedValue(image),release:jest.fn()};
  (ImageManipulator.manipulate as jest.Mock).mockReturnValue(context);
  const pending=readAccurateVideoFrames('file:///clip.mp4');events.sourceLoad({videoSource:{uri:'file:///clip.mp4'},duration:30});
  expect(await pending).toEqual([3000,15000,27000].map(timeMs=>({timeMs,base64:'encoded'})));
  expect(player.generateThumbnailsAsync).toHaveBeenCalledWith([3,15,27],{maxWidth:1600,maxHeight:1600});
  expect(FileSystem.deleteAsync).toHaveBeenCalledTimes(3);expect(image.release).toHaveBeenCalledTimes(3);expect(context.release).toHaveBeenCalledTimes(3);
  thumbnails.forEach(thumbnail=>expect(thumbnail.release).toHaveBeenCalledTimes(1));expect(player.release).toHaveBeenCalledTimes(1);
});
it('encoding failure retains no native image references or partial returned batch', async () => {
  const {player,events}=fixture();const thumbnails=[0,1,2].map(()=>({release:jest.fn()}));
  player.generateThumbnailsAsync.mockResolvedValue(thumbnails);
  const context={renderAsync:jest.fn().mockRejectedValue(new Error('encode failed')),release:jest.fn()};
  (ImageManipulator.manipulate as jest.Mock).mockReturnValue(context);
  const pending=readAccurateVideoFrames('file:///clip.mp4');events.sourceLoad({videoSource:{uri:'file:///clip.mp4'},duration:30});
  await expect(pending).rejects.toThrow('encode failed');expect(context.release).toHaveBeenCalledTimes(1);
  thumbnails.forEach(thumbnail=>expect(thumbnail.release).toHaveBeenCalledTimes(1));expect(player.release).toHaveBeenCalledTimes(1);
});

describe('wardrobeVideoSampleTimes', () => {
  it('samples across the full closet video from 4% to 96% honoring minFrames and maxFrames', () => {
    const shortTimes = wardrobeVideoSampleTimes(2);
    expect(shortTimes).toHaveLength(4);
    expect(shortTimes[0]).toBe(80);
    expect(shortTimes[shortTimes.length - 1]).toBe(1920);

    const mediumTimes = wardrobeVideoSampleTimes(18);
    expect(mediumTimes.length).toBeGreaterThanOrEqual(16);
    expect(mediumTimes.length).toBeLessThanOrEqual(24);
    expect(mediumTimes[0]).toBe(Math.floor(18000 * 0.04));
    expect(mediumTimes[mediumTimes.length - 1]).toBe(Math.floor(18000 * 0.96));

    const longTimes = wardrobeVideoSampleTimes(40);
    expect(longTimes).toHaveLength(24);
    expect(longTimes[0]).toBe(Math.floor(40000 * 0.04));
    expect(longTimes[longTimes.length - 1]).toBe(Math.floor(40000 * 0.96));
  });

  it('clamps maxFrames to at most 36 and supports custom targetIntervalMs', () => {
    const capped = wardrobeVideoSampleTimes(120, { maxFrames: 99, targetIntervalMs: 500 });
    expect(capped).toHaveLength(36);
    expect(wardrobeVideoSampleTimes(10, { targetIntervalMs: 2000, minFrames: 3, maxFrames: 10 })).toHaveLength(6);
  });

  it.each([0, -2, NaN, Infinity])('rejects invalid duration %s', duration => {
    expect(() => wardrobeVideoSampleTimes(duration)).toThrow();
  });
});

describe('readWardrobeVideoFrames', () => {
  it('extracts native frames across full wardrobe timeline, reports progress, and releases resources', async () => {
    const { player, events } = fixture();
    const thumbnails = Array.from({ length: 6 }, () => ({ release: jest.fn() }));
    player.generateThumbnailsAsync.mockResolvedValue(thumbnails);
    const image = {
      saveAsync: jest.fn().mockResolvedValue({ uri: 'file:///wardrobe-frame.jpg', base64: 'frame-b64' }),
      release: jest.fn(),
    };
    const context = { renderAsync: jest.fn().mockResolvedValue(image), release: jest.fn() };
    (ImageManipulator.manipulate as jest.Mock).mockReturnValue(context);

    const progressEvents: Array<[number, number]> = [];
    const pending = readWardrobeVideoFrames('file:///closet.mov', undefined, {
      maxFrames: 6,
      maxDimension: 1024,
      onFrameProgress: (done, total) => progressEvents.push([done, total]),
    });

    events.sourceLoad({ videoSource: { uri: 'file:///closet.mov' }, duration: 24 });
    const frames = await pending;

    expect(frames).toHaveLength(6);
    expect(frames[0].timeMs).toBe(Math.floor(24000 * 0.04));
    expect(frames[5].timeMs).toBe(Math.floor(24000 * 0.96));
    expect(player.generateThumbnailsAsync).toHaveBeenCalledWith(
      frames.map(f => f.timeMs / 1000),
      { maxWidth: 1024, maxHeight: 1024 }
    );
    expect(progressEvents).toEqual([[1, 6], [2, 6], [3, 6], [4, 6], [5, 6], [6, 6]]);
    expect(FileSystem.deleteAsync).toHaveBeenCalledTimes(6);
    expect(image.release).toHaveBeenCalledTimes(6);
    expect(context.release).toHaveBeenCalledTimes(6);
    thumbnails.forEach(t => expect(t.release).toHaveBeenCalledTimes(1));
    expect(player.release).toHaveBeenCalledTimes(1);
  });

  it('aborts mid-encoding on native and cleans up all thumbnails and temporary files', async () => {
    const { player, events } = fixture();
    const controller = new AbortController();
    const thumbnails = Array.from({ length: 4 }, () => ({ release: jest.fn() }));
    player.generateThumbnailsAsync.mockResolvedValue(thumbnails);

    let callCount = 0;
    const image = {
      saveAsync: jest.fn().mockImplementation(async () => {
        callCount++;
        if (callCount === 2) controller.abort();
        return { uri: `file:///temp-${callCount}.jpg`, base64: `b64-${callCount}` };
      }),
      release: jest.fn(),
    };
    const context = { renderAsync: jest.fn().mockResolvedValue(image), release: jest.fn() };
    (ImageManipulator.manipulate as jest.Mock).mockReturnValue(context);

    const pending = readWardrobeVideoFrames('file:///closet.mov', controller.signal, { maxFrames: 4 });
    events.sourceLoad({ videoSource: { uri: 'file:///closet.mov' }, duration: 10 });

    await expect(pending).rejects.toMatchObject({ name: 'AbortError' });
    expect(FileSystem.deleteAsync).toHaveBeenCalledTimes(2);
    expect(image.release).toHaveBeenCalledTimes(2);
    expect(context.release).toHaveBeenCalledTimes(2);
    thumbnails.forEach(t => expect(t.release).toHaveBeenCalledTimes(1));
    expect(player.release).toHaveBeenCalledTimes(1);
  });

  it('extracts frames on Web using HTML5 <video> and offscreen <canvas>', async () => {
    Object.defineProperty(Platform, 'OS', { configurable: true, value: 'web' });

    const listeners: Record<string, Array<() => void>> = {};
    const mockVideo: any = {
      preload: '',
      muted: false,
      playsInline: false,
      duration: 12,
      videoWidth: 1920,
      videoHeight: 1080,
      readyState: 0,
      _currentTime: 0,
      _src: '',
      pause: jest.fn(),
      removeAttribute: jest.fn(),
      load: jest.fn(),
      addEventListener: jest.fn((event: string, cb: () => void) => {
        listeners[event] = listeners[event] || [];
        listeners[event].push(cb);
      }),
      removeEventListener: jest.fn((event: string, cb: () => void) => {
        listeners[event] = (listeners[event] || []).filter(fn => fn !== cb);
      }),
    };
    Object.defineProperty(mockVideo, 'src', {
      get: () => mockVideo._src,
      set: (val: string) => {
        mockVideo._src = val;
        if (val) {
          mockVideo.readyState = 1;
          queueMicrotask(() => {
            (listeners.loadedmetadata || []).forEach(cb => cb());
          });
        }
      },
    });
    Object.defineProperty(mockVideo, 'currentTime', {
      get: () => mockVideo._currentTime,
      set: (val: number) => {
        mockVideo._currentTime = val;
        mockVideo.readyState = 2;
        queueMicrotask(() => {
          (listeners.seeked || []).forEach(cb => cb());
        });
      },
    });

    const drawImage = jest.fn();
    const mockCanvas: any = {
      width: 0,
      height: 0,
      getContext: jest.fn(() => ({ drawImage })),
      toDataURL: jest.fn(() => `data:image/jpeg;base64,webframe-${Math.round(mockVideo._currentTime * 1000)}`),
    };

    const originalDocument = (globalThis as any).document;
    (globalThis as any).document = {
      createElement: jest.fn((tag: string) => (tag === 'video' ? mockVideo : mockCanvas)),
    };

    try {
      const progress: Array<[number, number]> = [];
      const frames = await readWardrobeVideoFrames('blob:http://localhost/closet-123', undefined, {
        maxFrames: 4,
        maxDimension: 1280,
        onFrameProgress: (done, total) => progress.push([done, total]),
      });

      expect(frames).toHaveLength(4);
      expect(frames[0].timeMs).toBe(Math.floor(12000 * 0.04));
      expect(frames[3].timeMs).toBe(Math.floor(12000 * 0.96));
      expect(frames[0].base64).toMatch(/^webframe-/);
      expect(drawImage).toHaveBeenCalledTimes(4);
      expect(progress).toEqual([[1, 4], [2, 4], [3, 4], [4, 4]]);
      // Cleaned up canvas and video after extraction
      expect(mockCanvas.width).toBe(0);
      expect(mockCanvas.height).toBe(0);
      expect(mockVideo.pause).toHaveBeenCalled();
    } finally {
      (globalThis as any).document = originalDocument;
    }
  });

  it('aborts cleanly on Web when AbortSignal fires before seek completes', async () => {
    Object.defineProperty(Platform, 'OS', { configurable: true, value: 'web' });
    const controller = new AbortController();

    const listeners: Record<string, Array<() => void>> = {};
    const mockVideo: any = {
      duration: 10,
      videoWidth: 640,
      videoHeight: 480,
      readyState: 0,
      currentTime: 0,
      pause: jest.fn(),
      removeAttribute: jest.fn(),
      load: jest.fn(),
      addEventListener: jest.fn((event: string, cb: () => void) => {
        listeners[event] = listeners[event] || [];
        listeners[event].push(cb);
      }),
      removeEventListener: jest.fn((event: string, cb: () => void) => {
        listeners[event] = (listeners[event] || []).filter(fn => fn !== cb);
      }),
    };
    Object.defineProperty(mockVideo, 'src', {
      get: () => '',
      set: (val: string) => {
        if (val) {
          queueMicrotask(() => (listeners.loadedmetadata || []).forEach(cb => cb()));
        }
      },
    });
    const mockCanvas: any = {
      width: 0,
      height: 0,
      getContext: jest.fn(() => ({ drawImage: jest.fn() })),
      toDataURL: jest.fn(() => 'data:image/jpeg;base64,abc'),
    };
    const originalDocument = (globalThis as any).document;
    (globalThis as any).document = {
      createElement: jest.fn((tag: string) => (tag === 'video' ? mockVideo : mockCanvas)),
    };

    try {
      const pending = readWardrobeVideoFrames('blob:http://localhost/hang', controller.signal, { maxFrames: 4 });
      await Promise.resolve();
      await Promise.resolve();
      controller.abort();
      await expect(pending).rejects.toMatchObject({ name: 'AbortError' });
      expect(mockCanvas.width).toBe(0);
      expect(mockVideo.pause).toHaveBeenCalled();
    } finally {
      (globalThis as any).document = originalDocument;
    }
  });
});
