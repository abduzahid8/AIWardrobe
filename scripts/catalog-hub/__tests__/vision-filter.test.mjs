import test from 'node:test';
import assert from 'node:assert/strict';
import sharp from 'sharp';
import {
  DEFAULT_BG_THRESHOLDS,
  analyzeBackgroundCleanliness,
  classifyProductImage,
  classifyProductImageBatch,
  pickBestProductOnlyImage,
} from '../vision-filter.mjs';

async function makeCleanStudioJpeg(width = 240, height = 240) {
  // White studio backdrop with a dark centered garment box
  const overlay = await sharp({
    create: { width: 100, height: 120, channels: 3, background: { r: 35, g: 55, b: 85 } },
  })
    .png()
    .toBuffer();

  return sharp({
    create: { width, height, channels: 3, background: { r: 248, g: 248, b: 248 } },
  })
    .composite([{ input: overlay, left: 70, top: 60 }])
    .jpeg({ quality: 92 })
    .toBuffer();
}

async function makeBusyDarkBackgroundJpeg(width = 240, height = 240) {
  // Alternating dark/bright high-contrast checkerboard around the perimeter
  const raw = Buffer.alloc(width * height * 3);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = (y * width + x) * 3;
      const dark = ((Math.floor(x / 8) + Math.floor(y / 8)) % 2) === 0;
      raw[idx] = dark ? 20 : 30;
      raw[idx + 1] = dark ? 35 : 150;
      raw[idx + 2] = dark ? 45 : 210;
    }
  }
  return sharp(raw, { raw: { width, height, channels: 3 } })
    .jpeg({ quality: 90 })
    .toBuffer();
}

test('analyzeBackgroundCleanliness passes clean white studio images and rejects busy dark borders', async () => {
  assert.equal(DEFAULT_BG_THRESHOLDS.minBorderLuma, 175);

  const cleanBuf = await makeCleanStudioJpeg();
  const cleanMetrics = await analyzeBackgroundCleanliness(cleanBuf);
  assert.equal(cleanMetrics.bgClean, true);
  assert.ok(cleanMetrics.borderMeanLuma >= 230);
  assert.ok(cleanMetrics.borderStdDev <= 10);

  const busyBuf = await makeBusyDarkBackgroundJpeg();
  const busyMetrics = await analyzeBackgroundCleanliness(busyBuf);
  assert.equal(busyMetrics.bgClean, false);
  assert.ok(busyMetrics.borderMeanLuma < 175 || busyMetrics.borderStdDev > 32);
});

test('classifyProductImage rejects mocked Apple Vision face, human, and body-pose detections and passes clean product-only', async () => {
  const cleanBuf = await makeCleanStudioJpeg();
  const busyBuf = await makeBusyDarkBackgroundJpeg();

  // 1. Clean product-only passes when Vision reports zero person/face/pose
  const pass = await classifyProductImage(cleanBuf, {
    visionResult: {
      faceCount: 0,
      maxFaceConfidence: 0,
      humanCount: 0,
      maxHumanConfidence: 0,
      poseCount: 0,
      poseKeypointsCount: 0,
      error: null,
    },
  });
  assert.equal(pass.pass, true);
  assert.equal(pass.verdict, 'pass_product_only');

  // 2. Face detected -> reject_person_or_model
  const faceReject = await classifyProductImage(cleanBuf, {
    visionResult: {
      faceCount: 1,
      maxFaceConfidence: 0.92,
      humanCount: 0,
      maxHumanConfidence: 0,
      poseCount: 0,
      poseKeypointsCount: 0,
      error: null,
    },
  });
  assert.equal(faceReject.pass, false);
  assert.equal(faceReject.verdict, 'reject_person_or_model');

  // 3. Human confidence >= 0.35 -> reject_person_or_model
  const humanReject = await classifyProductImage(cleanBuf, {
    visionResult: {
      faceCount: 0,
      maxFaceConfidence: 0,
      humanCount: 1,
      maxHumanConfidence: 0.52,
      poseCount: 0,
      poseKeypointsCount: 0,
      error: null,
    },
  });
  assert.equal(humanReject.pass, false);
  assert.equal(humanReject.verdict, 'reject_person_or_model');

  // 4. Body pose keypoints >= 3 (catches headless torso/legs) -> reject_person_or_model
  const poseReject = await classifyProductImage(cleanBuf, {
    visionResult: {
      faceCount: 0,
      maxFaceConfidence: 0,
      humanCount: 0,
      maxHumanConfidence: 0,
      poseCount: 1,
      poseKeypointsCount: 4,
      error: null,
    },
  });
  assert.equal(poseReject.pass, false);
  assert.equal(poseReject.verdict, 'reject_person_or_model');

  // 5. Busy background with no person -> reject_busy_background
  const bgReject = await classifyProductImage(busyBuf, {
    visionResult: {
      faceCount: 0,
      maxFaceConfidence: 0,
      humanCount: 0,
      maxHumanConfidence: 0,
      poseCount: 0,
      poseKeypointsCount: 0,
      error: null,
    },
  });
  assert.equal(bgReject.pass, false);
  assert.equal(bgReject.verdict, 'reject_busy_background');
});

test('pickBestProductOnlyImage skips model candidate [0] and selects clean product-only candidate [1]', async () => {
  const cleanBuf = await makeCleanStudioJpeg();
  const busyBuf = await makeBusyDarkBackgroundJpeg();

  let visionCallIdx = 0;
  const result = await pickBestProductOnlyImage(
    [
      'https://cdn.example.com/model-look-0.jpg',
      'https://cdn.example.com/product-clean-1.jpg',
      'https://cdn.example.com/extra-2.jpg',
    ],
    {
      delayMs: 0,
      fetch: async (url) => {
        if (url.includes('model-look-0')) {
          return new Response(cleanBuf, { status: 200, headers: { 'content-type': 'image/jpeg' } });
        }
        return new Response(cleanBuf, { status: 200, headers: { 'content-type': 'image/jpeg' } });
      },
      runVision: async () => {
        visionCallIdx += 1;
        if (visionCallIdx === 1) {
          return {
            faceCount: 1,
            maxFaceConfidence: 0.95,
            humanCount: 1,
            maxHumanConfidence: 0.9,
            poseCount: 1,
            poseKeypointsCount: 12,
            error: null,
          };
        }
        return {
          faceCount: 0,
          maxFaceConfidence: 0,
          humanCount: 0,
          maxHumanConfidence: 0,
          poseCount: 0,
          poseKeypointsCount: 0,
          error: null,
        };
      },
    }
  );

  assert.equal(result.pass, true);
  assert.equal(result.url, 'https://cdn.example.com/product-clean-1.jpg');
  assert.equal(result.attemptedCount, 2);
  assert.equal(result.attempts[0].status, 'reject_person_or_model');
  assert.equal(result.attempts[1].status, 'pass_product_only');

  // Batch classification smoke check
  const batch = await classifyProductImageBatch(
    [
      { id: 'clean', buffer: cleanBuf },
      { id: 'busy', buffer: busyBuf },
    ],
    { skipAppleVision: true }
  );
  assert.equal(batch.length, 2);
  assert.equal(batch[0].pass, true);
  assert.equal(batch[1].pass, false);
  assert.equal(batch[1].verdict, 'reject_busy_background');
});
