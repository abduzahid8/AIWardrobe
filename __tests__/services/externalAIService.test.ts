import { buildImageDataUrl, ExternalAIService } from '../../src/services/externalAIService';
import { supabase } from '../../lib/supabase';

jest.mock('../../lib/supabase', () => ({
  supabase: {
    functions: {
      invoke: jest.fn(),
    },
  },
}));

const mockedInvoke = supabase.functions.invoke as jest.Mock;

describe('ExternalAIService', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    jest.spyOn(console, 'error').mockImplementation(() => {});
  });

  afterEach(() => {
    jest.restoreAllMocks();
  });

  it('uses the studio_photo operation and returns the cutout image', async () => {
    mockedInvoke.mockResolvedValue({
      data: {
        success: true,
        cutoutUrl: 'https://cdn.example.com/cutout.png',
        classification: {
          category: 'shirt',
          section: 'tops',
          confidence: 0.91,
          attributes: {
            style: 'casual',
            color: 'blue',
            material: 'cotton',
          },
        },
        description: 'Blue cotton shirt',
      },
      error: null,
    });

    const result = await ExternalAIService.processStudioPhoto('abc123');

    expect(mockedInvoke).toHaveBeenCalledWith('ai-process', {
      signal: expect.anything(),
      body: {
        image: 'abc123',
        operation: 'classify',
      },
    });
    expect(result.success).toBe(true);
    expect(result.imageUrl).toBe('data:image/jpeg;base64,abc123');
    expect(result.cutoutUrl).toBe('https://cdn.example.com/cutout.png');
    expect(result.steps).toEqual(['nvidia_classify']);
  });

  it('falls back to the original image when studio processing fails', async () => {
    mockedInvoke.mockResolvedValue({
      data: {
        success: false,
        error: 'processing failed',
      },
      error: null,
    });

    const result = await ExternalAIService.processStudioPhoto('abc123');

    expect(result.success).toBe(false);
    expect(result.imageUrl).toBe('data:image/jpeg;base64,abc123');
    expect(result.steps).toEqual(['error_fallback']);
  });
  it.each([
    ['FunctionsFetchError', 'fetch failed', 'network'],
    ['TimeoutError', 'request expired', 'timeout'],
    ['Error', 'provider rejected request', 'provider'],
  ])('classifies %s failures for offline retry without exposing provider bodies', async (name, message, expected) => {
    mockedInvoke.mockResolvedValue({ data: null, error: Object.assign(new Error(message), { name }) });
    const result = await ExternalAIService.classifyOnly('photo');
    expect(result.success).toBe(false);
    expect(result.failureKind).toBe(expected);
  });

});

describe('video frame batch contract', () => {
  const classification = { category: 'jacket', section: 'outerwear', confidence: 0, attributes: { style: 'casual', color: 'beige', material: null } };
  it('sends all frames once and binds each returned index to its original image', async () => {
    const invoke = supabase.functions.invoke as jest.Mock;
    invoke.mockResolvedValueOnce({ data: { success: true, frames: [0,1].map(frameIndex => ({ frameIndex, classification })) }, error: null });
    const results = await ExternalAIService.processVideoFrames(['first', 'second']);
    expect(invoke).toHaveBeenLastCalledWith('ai-process', { signal: expect.anything(), body: { operation: 'classify_frames', frames: ['first', 'second'] } });
    expect(results.map(result => result.imageUrl)).toEqual(['data:image/jpeg;base64,first', 'data:image/jpeg;base64,second']);
  });
  it.each([[], [{ frameIndex: 1, classification }], [{ frameIndex: 0 }]].map(frames => [frames]))('rejects incomplete or misbound batches %j', async frames => {
    (supabase.functions.invoke as jest.Mock).mockResolvedValueOnce({ data: { success: true, frames }, error: null });
    await expect(ExternalAIService.processVideoFrames(['first'])).rejects.toThrow();
  });
});

describe('complete scan request deadline', () => {
 beforeEach(() => { jest.useFakeTimers(); mockedInvoke.mockReset(); });
 afterEach(() => { jest.useRealTimers(); });
 it('ends a stalled photo call without publishing a classification, even if transport ignores abort', async () => {
  let complete: (value:any)=>void;
  mockedInvoke.mockImplementationOnce(() => new Promise(resolve => { complete=resolve; }));
  const pending=ExternalAIService.classifyOnly('original');
  await Promise.resolve();const signal=mockedInvoke.mock.calls[0][1].signal;
  await jest.advanceTimersByTimeAsync(60_000);
  const result=await pending;
  expect(result).toMatchObject({success:false,failureKind:'timeout',classification:null,imageUrl:'data:image/jpeg;base64,original'});
  expect(signal.aborted).toBe(true);
  complete!({data:{success:true,classification:{category:'jacket'}},error:null});await Promise.resolve();
  expect(result.success).toBe(false);expect(jest.getTimerCount()).toBe(0);
 });
 it.each([1,3])('bounds a stalled %i-frame video batch by its sequential server budget', async count => {
  mockedInvoke.mockImplementationOnce(() => new Promise(()=>{}));
  const pending=ExternalAIService.processVideoFrames(Array(count).fill('frame'));
  const rejection=expect(pending).rejects.toMatchObject({name:'TimeoutError'});
  await Promise.resolve();await jest.advanceTimersByTimeAsync(count*45_000+15_000);
  await rejection;expect(mockedInvoke.mock.calls[0][1].signal.aborted).toBe(true);
  expect(jest.getTimerCount()).toBe(0);
 });
 it('clears the deadline after a quick provider failure', async () => {
  mockedInvoke.mockResolvedValueOnce({data:null,error:new Error('provider rejected')});
  await ExternalAIService.classifyOnly('original');expect(jest.getTimerCount()).toBe(0);
 });
});

describe('digitizeWardrobeFrames batch contract', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    mockedInvoke.mockReset();
  });

  const sampleItem = (category: string, section: string, idx: number) => ({
    category,
    section,
    specificType: category,
    color: 'navy',
    colorHex: '#1B2A4A',
    pattern: 'solid',
    material: 'cotton',
    style: 'casual',
    description: `Navy ${category}`,
    confidence: 0.92,
    bbox: [0.1, 0.1, 0.3, 0.6] as [number, number, number, number],
    cropDataUrl: `data:image/jpeg;base64,crop-${idx}`,
  });

  it('chunks frames into batches of up to 8 (saving daily quota) and preserves global frameIndex & timestampsMs', async () => {
    const frames = Array.from({ length: 14 }, (_, i) => `frame-${i}`);
    const timestamps = frames.map((_, i) => (i + 1) * 1000);

    mockedInvoke
      .mockResolvedValueOnce({
        data: {
          success: true,
          frames: Array.from({ length: 8 }, (_, i) => ({
            frameIndex: i,
            timestampMs: timestamps[i],
            items: [sampleItem('shirt', 'tops', i)],
          })),
        },
        error: null,
      })
      .mockResolvedValueOnce({
        data: {
          success: true,
          frames: Array.from({ length: 6 }, (_, i) => ({
            frameIndex: i,
            timestampMs: timestamps[8 + i],
            items: i === 0 ? [] : [sampleItem('jacket', 'outerwear', 8 + i)],
          })),
        },
        error: null,
      });

    const response = await ExternalAIService.digitizeWardrobeFrames(frames, timestamps);

    expect(response.success).toBe(true);
    expect(response.frames).toHaveLength(14);
    expect(mockedInvoke).toHaveBeenCalledTimes(2);
    expect(mockedInvoke.mock.calls[0][1].body).toEqual({
      operation: 'digitize_wardrobe_frames',
      frames: frames.slice(0, 8),
      timestampsMs: timestamps.slice(0, 8),
    });
    expect(mockedInvoke.mock.calls[1][1].body).toEqual({
      operation: 'digitize_wardrobe_frames',
      frames: frames.slice(8, 14),
      timestampsMs: timestamps.slice(8, 14),
    });
    expect(response.frames[8].items).toEqual([]);
    expect(response.frames[13].frameIndex).toBe(13);
    expect(response.frames[13].timestampMs).toBe(14000);
    expect(response.frames[13].items[0].cropDataUrl).toBe('data:image/jpeg;base64,crop-13');
  });

  it('rejects empty/invalid frame arrays and mismatched timestamps before invoking edge function', async () => {
    await expect(ExternalAIService.digitizeWardrobeFrames([])).rejects.toThrow('Invalid video frames');
    await expect(ExternalAIService.digitizeWardrobeFrames(['  '])).rejects.toThrow('Invalid video frames');
    await expect(ExternalAIService.digitizeWardrobeFrames(['a', 'b'], [1000])).rejects.toThrow('Invalid frame timestamps');
    await expect(ExternalAIService.digitizeWardrobeFrames(['a'], [-5])).rejects.toThrow('Invalid frame timestamps');
    expect(mockedInvoke).not.toHaveBeenCalled();
  });

  it('rejects malformed or incomplete chunk responses', async () => {
    mockedInvoke.mockResolvedValueOnce({
      data: { success: true, frames: [{ frameIndex: 1, items: [] }] },
      error: null,
    });
    await expect(ExternalAIService.digitizeWardrobeFrames(['f0'])).rejects.toThrow();

    mockedInvoke.mockResolvedValueOnce({
      data: { success: false, error: 'ai_classification_unavailable' },
      error: null,
    });
    await expect(ExternalAIService.digitizeWardrobeFrames(['f0'])).rejects.toThrow('ai_classification_unavailable');
  });

  it('aborts cleanly via AbortSignal and enforces chunk deadlines with zero leaked timers', async () => {
    jest.useFakeTimers();
    const controller = new AbortController();
    mockedInvoke.mockImplementationOnce(() => new Promise(() => {}));

    const pending = ExternalAIService.digitizeWardrobeFrames(['f0', 'f1'], [1000, 2000], controller.signal);
    const rejection = expect(pending).rejects.toMatchObject({ name: 'AbortError' });
    await Promise.resolve();
    const internalSignal = mockedInvoke.mock.calls[0][1].signal;
    controller.abort();
    await rejection;
    expect(internalSignal.aborted).toBe(true);
    expect(jest.getTimerCount()).toBe(0);

    // Timeout deadline when transport stalls and ignores abort (2 frames -> 60s min; 8 frames -> capped at 135s)
    mockedInvoke.mockImplementationOnce(() => new Promise(() => {}));
    const stalled = ExternalAIService.digitizeWardrobeFrames(['f0', 'f1']);
    const stalledRejection = expect(stalled).rejects.toMatchObject({ name: 'TimeoutError' });
    await Promise.resolve();
    await jest.advanceTimersByTimeAsync(60_000);
    await stalledRejection;
    expect(jest.getTimerCount()).toBe(0);

    mockedInvoke.mockImplementationOnce(() => new Promise(() => {}));
    const stalled8 = ExternalAIService.digitizeWardrobeFrames(Array.from({ length: 8 }, (_, i) => `f${i}`));
    const stalled8Rejection = expect(stalled8).rejects.toMatchObject({ name: 'TimeoutError' });
    await Promise.resolve();
    await jest.advanceTimersByTimeAsync(135_000);
    await stalled8Rejection;
    expect(jest.getTimerCount()).toBe(0);
    jest.useRealTimers();
  });

  it('preserves completed earlier chunks if a later chunk hits 403 feature_limit_reached or transient 503, while rejecting chunk-1 quota denial with status/code', async () => {
    const warnSpy = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
    try {
      const frames = Array.from({ length: 12 }, (_, i) => `frame-${i}`);
      const timestamps = frames.map((_, i) => (i + 1) * 1000);

      // Chunk 1 succeeds, chunk 2 hits 403 feature_limit_reached -> returns chunk 1 frames instead of discarding burned quota
      mockedInvoke
        .mockResolvedValueOnce({
          data: {
            success: true,
            frames: Array.from({ length: 8 }, (_, i) => ({
              frameIndex: i,
              timestampMs: timestamps[i],
              items: [sampleItem('shirt', 'tops', i)],
            })),
          },
          error: null,
        })
        .mockResolvedValueOnce({
          data: null,
          error: Object.assign(new Error('Edge Function returned a non-2xx status code'), {
            context: {
              status: 403,
              json: async () => ({ error: 'feature_limit_reached' }),
            },
          }),
        });

      const chunkUpdates: Array<[number, number]> = [];
      const partialRes = await ExternalAIService.digitizeWardrobeFrames(
        frames,
        timestamps,
        undefined,
        (done, total) => chunkUpdates.push([done, total])
      );
      expect(partialRes.success).toBe(true);
      expect(partialRes.frames).toHaveLength(8);
      expect(chunkUpdates).toEqual([[8, 12]]);

      // Chunk 1 itself failing with 403 feature_limit_reached MUST throw with status & code
      mockedInvoke.mockResolvedValueOnce({
        data: null,
        error: Object.assign(new Error('Edge Function returned a non-2xx status code'), {
          context: {
            status: 403,
            json: async () => ({ error: 'feature_limit_reached' }),
          },
        }),
      });
      await expect(ExternalAIService.digitizeWardrobeFrames(['f0'])).rejects.toMatchObject({
        message: 'feature_limit_reached',
        code: 'feature_limit_reached',
        status: 403,
      });

      // Chunk 1 empty (0 items) + Chunk 2 hits 403/429 MUST throw instead of returning empty frames ("No clothing found")
      for (const [status, code] of [
        [403, 'feature_limit_reached'],
        [429, 'rate_limited'],
      ] as const) {
        mockedInvoke
          .mockResolvedValueOnce({
            data: {
              success: true,
              frames: Array.from({ length: 8 }, (_, i) => ({
                frameIndex: i,
                timestampMs: timestamps[i],
                items: [],
              })),
            },
            error: null,
          })
          .mockResolvedValueOnce({
            data: null,
            error: Object.assign(new Error('Edge Function returned a non-2xx status code'), {
              context: {
                status,
                json: async () => ({ error: code }),
              },
            }),
          });

        await expect(ExternalAIService.digitizeWardrobeFrames(frames, timestamps)).rejects.toMatchObject({
          message: code,
          code,
          status,
        });
      }

      // buildImageDataUrl normalizes image/jpg to image/jpeg
      expect(buildImageDataUrl('data:image/jpg;base64,AA==')).toBe('data:image/jpeg;base64,AA==');
    } finally {
      warnSpy.mockRestore();
    }
  });
});

describe('enhancePhoto contract', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    jest.spyOn(console, 'error').mockImplementation(() => {});
  });
  afterEach(() => {
    jest.useRealTimers();
    jest.restoreAllMocks();
  });

  it('invokes ai-process enhance_photo with defaults and returns pure-white studio result', async () => {
    mockedInvoke.mockResolvedValueOnce({
      data: {
        success: true,
        enhancedImageDataUrl: 'data:image/jpeg;base64,/9j/enhanced==',
        mimeType: 'image/jpeg',
        width: 1500,
        height: 2000,
        provider: 'gemini',
        dewrinkled: true,
        backgroundHex: '#FFFFFF',
        latencyMs: 3210,
      },
      error: null,
    });

    const result = await ExternalAIService.enhancePhoto('rawBase64Photo');
    expect(mockedInvoke).toHaveBeenCalledWith('ai-process', {
      signal: expect.anything(),
      body: {
        image: 'rawBase64Photo',
        operation: 'enhance_photo',
        dewrinkle: true,
        backgroundHex: '#FFFFFF',
        outputFormat: 'jpeg',
      },
    });
    expect(mockedInvoke.mock.calls[0][1].body).not.toHaveProperty('imageBase64');
    expect(result).toEqual({
      success: true,
      enhancedImageDataUrl: 'data:image/jpeg;base64,/9j/enhanced==',
      mimeType: 'image/jpeg',
      width: 1500,
      height: 2000,
      provider: 'gemini',
      dewrinkled: true,
      backgroundHex: '#FFFFFF',
      latencyMs: 3210,
    });
  });

  it('forwards custom options and respects custom timeoutMs deadline', async () => {
    jest.useFakeTimers();
    mockedInvoke.mockImplementationOnce(() => new Promise(() => {}));
    const pending = ExternalAIService.enhancePhoto('photo', {
      dewrinkle: false,
      backgroundHex: '#FFFFFF',
      outputFormat: 'png',
      timeoutMs: 25_000,
    });
    await Promise.resolve();
    expect(mockedInvoke).toHaveBeenCalledWith('ai-process', {
      signal: expect.anything(),
      body: {
        image: 'photo',
        operation: 'enhance_photo',
        dewrinkle: false,
        backgroundHex: '#FFFFFF',
        outputFormat: 'png',
      },
    });
    const signal = mockedInvoke.mock.calls[0][1].signal;
    await jest.advanceTimersByTimeAsync(25_000);
    const result = await pending;
    expect(result).toMatchObject({
      success: false,
      failureKind: 'timeout',
    });
    expect(signal.aborted).toBe(true);
    expect(jest.getTimerCount()).toBe(0);
  });

  it.each([
    ['FunctionsFetchError', 'network offline', 'network'],
    ['TimeoutError', 'AI request timeout', 'timeout'],
    ['Error', 'enhance_unavailable', 'provider'],
  ] as const)('maps %s failure to failureKind=%s', async (name, message, expectedKind) => {
    mockedInvoke.mockResolvedValueOnce({
      data: null,
      error: Object.assign(new Error(message), { name }),
    });
    const result = await ExternalAIService.enhancePhoto('photo');
    expect(result).toMatchObject({
      success: false,
      error: message,
      failureKind: expectedKind,
    });
  });

  it('extracts Edge Function HTTP JSON error details and rejects empty payloads without network calls', async () => {
    const empty = await ExternalAIService.enhancePhoto('   ');
    expect(empty).toMatchObject({ success: false, failureKind: 'provider' });
    expect(mockedInvoke).not.toHaveBeenCalled();

    mockedInvoke.mockResolvedValueOnce({
      data: null,
      error: Object.assign(new Error('Edge Function returned a non-2xx status code'), {
        context: { json: async () => ({ error: 'enhance_unavailable' }) },
      }),
    });
    const httpErr = await ExternalAIService.enhancePhoto('photo');
    expect(httpErr).toMatchObject({
      success: false,
      error: 'enhance_unavailable',
      failureKind: 'provider',
    });
  });
});
