import bank from '../../backend/mannequin-stage1/bucket_parameters.json';
import axios from 'axios';
import { supabase } from '../../lib/supabase';
import { virtualTryOn } from '../../src/services/ai/scanService';
import { deriveMannequinFromPhoto, renderMultiGarmentOutfit } from '../../src/services/mannequinService';
import {
  adjustFit,
  bucketForFit,
  manualSpec,
  outfitPasses,
  readFit,
  toggleGarment,
} from '../../src/services/mannequinFit';
import type { GarmentTryOnInput } from '../../src/types/mannequin';

jest.mock('../../src/config/env', () => {
  const Config = {
    supabase: { url: 'https://test.supabase.co', anonKey: 'test-key' },
    api: { url: 'http://localhost:3000', tryonWorkerUrl: 'https://worker.test' },
  };
  return { __esModule: true, Config, default: Config };
});
jest.mock('axios');
jest.mock('expo-crypto', () => ({ randomUUID: () => 'f74e1265-4e31-4f4e-9db3-9bc5a995e72f' }));
jest.mock('expo-image-manipulator', () => ({
  manipulateAsync: jest
    .fn()
    .mockResolvedValue({ uri: 'file:///tmp/normalized.jpg', width: 768, height: 1024, base64: 'bm9ybQ==' }),
  SaveFormat: { JPEG: 'jpeg', PNG: 'png' },
}));

beforeEach(() => {
  jest.clearAllMocks();
  (supabase.auth.getSession as jest.Mock).mockResolvedValue({
    data: { session: { access_token: 'test-token', user: { id: 'user-1' } } },
  });
});

it('round trips every canonical bucket and reverses waist width to taper', () => {
  const ids = new Set<string>();
  for (const genderModel of ['male', 'female'] as const)
    for (let height = 0; height < 3; height++)
      for (let shoulders = 0; shoulders < 3; shoulders++)
        for (let taper = 0; taper < 3; taper++)
          for (let build = 0; build < 4; build++) {
            const fit = { genderModel, height, shoulders, taper, build };
            const id = bucketForFit(fit);
            expect(readFit(id)).toEqual(fit);
            ids.add(id);
          }
  expect(ids.size).toBe(216);
  expect(ids).toEqual(new Set(bank.buckets.map((item) => item.id)));
  expect(adjustFit(manualSpec(), { genderModel: 'female', taper: 2 }).mannequinBucketId).toBe(
    'f_h1_sh1_wt0_b1'
  );
  expect(() => readFit('m_h3_sh0_wt0_b0')).toThrow();
});

it('never converts visual controls into new physical measurements', () => {
  const original = manualSpec('male', 'average', 180);
  const spec = adjustFit(original, { height: 0, shoulders: 0, taper: 0, build: 3 });
  expect(spec.estimatedMeasurementsCm).toEqual(original.estimatedMeasurementsCm);
  expect(spec.estimatedMeasurementsCm.chestCm).toBeNull();
  expect(spec.adjustedAt).toBeDefined();
  expect(spec.retainSourcePhoto).toBe(false);
});

const item = (slot: GarmentTryOnInput['slot']): GarmentTryOnInput => ({
  id: slot,
  slot,
  imageUri: 'https://example.test/p.png',
});
it('routes one-pieces alone, outerwear as the active top, and omits footwear', () => {
  const outfit = outfitPasses([item('top'), item('layer'), item('accessory'), item('shoes'), item('bottom')]);
  expect(outfit).toEqual([item('bottom'), item('layer')]);
  expect(toggleGarment(outfit, item('top'), false)).toEqual([item('bottom'), item('top')]);
  expect(toggleGarment(outfit, item('top'), true)).toEqual([item('top')]);
  expect(toggleGarment(outfit, item('dress'), false)).toEqual([item('dress')]);
  expect(toggleGarment(outfit, item('layer'), false)).toEqual([item('bottom')]);
});

it.each([400, 401, 403, 422, 429])('never bypasses a %i on derivation or rendering', async (status) => {
  axios.post = jest.fn().mockRejectedValue({ response: { status, data: { code: 'DENIED' } } });
  await expect(
    deriveMannequinFromPhoto({
      photoUri: 'file:///photo.jpg',
      genderModel: 'female',
      photoProcessingConsent: true,
    })
  ).rejects.toMatchObject({ status, code: 'DENIED' });
  await expect(
    renderMultiGarmentOutfit({
      mannequinSpec: manualSpec(),
      garments: [item('top')],
      photoProcessingConsent: true,
    })
  ).rejects.toMatchObject({ status, code: 'DENIED' });
  expect(axios.post).toHaveBeenCalledTimes(2);
});

it('does not transmit private photos through the legacy call without consent', async () => {
  await expect(virtualTryOn('private', 'garment')).rejects.toMatchObject({ code: 'CONSENT_REQUIRED' });
  expect(axios.post).not.toHaveBeenCalled();
});

it('refuses a spec that claims photo retention', async () => {
  axios.post = jest
    .fn()
    .mockResolvedValue({ data: { success: true, bodySpec: { ...manualSpec(), retainSourcePhoto: true } } });
  await expect(
    deriveMannequinFromPhoto({
      photoUri: 'file:///photo.jpg',
      genderModel: 'male',
      photoProcessingConsent: true,
    })
  ).rejects.toMatchObject({ status: 502 });
});
