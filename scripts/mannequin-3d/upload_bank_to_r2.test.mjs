import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import test from 'node:test';
import {
  isAllowedObjectKey,
  remoteObjectMatches,
  runUpload,
} from './upload_bank_to_r2.mjs';

const sampleBuckets = [
  'm_h0_sh0_wt0_b0',
  'f_h1_sh0_wt1_b3',
  'm_h2_sh2_wt0_b2',
  'm_h1_sh2_wt2_b3',
  'f_h2_sh2_wt2_b3',
];

function makeObject(key) {
  const body = Buffer.from(`fixture:${key}`);
  const md5 = crypto.createHash('md5').update(body).digest();
  return {
    key,
    body,
    size: body.length,
    sha256: crypto.createHash('sha256').update(body).digest('hex'),
    md5Hex: md5.toString('hex'),
    contentMd5: md5.toString('base64'),
    contentType: key.endsWith('.png') ? 'image/png' : 'application/json',
  };
}

function makePlan() {
  const plan = [];
  for (const gender of ['m', 'f']) {
    for (let height = 0; height < 3; height += 1) {
      for (let shoulders = 0; shoulders < 3; shoulders += 1) {
        for (let waist = 0; waist < 3; waist += 1) {
          for (let build = 0; build < 4; build += 1) {
            const id = `${gender}_h${height}_sh${shoulders}_wt${waist}_b${build}`;
            for (const filename of [
              'front_rgb.png',
              'left34_rgb.png',
              'right34_rgb.png',
              'front_mask.png',
              'dwpose.json',
              'meta.json',
            ]) {
              plan.push(makeObject(`mannequins/v1/${id}/${filename}`));
            }
          }
        }
      }
    }
  }
  plan.push(makeObject('mannequins/v1/manifest.json'));
  return plan;
}

test('allowlist accepts only approved bank assets and rejects traversal or person-photo keys', () => {
  assert.equal(isAllowedObjectKey('mannequins/v1/m_h0_sh0_wt0_b0/front_rgb.png'), true);
  assert.equal(isAllowedObjectKey('mannequins/v1/manifest.json'), true);
  assert.equal(isAllowedObjectKey('mannequins/v1/m_h0_sh0_wt0_b0/../../people/person_01_slim_m.jpg'), false);
  assert.equal(isAllowedObjectKey('mannequins/v1/person_01_slim_m/front_rgb.png'), false);
  assert.equal(isAllowedObjectKey('mannequins/v1/m_h0_sh0_wt0_b0/garment.png'), false);
  assert.equal(isAllowedObjectKey('assets/images/person_01_slim_m.jpg'), false);
});

test('remote ETag or stored SHA-256 determines idempotent checksum match', () => {
  const object = makeObject('mannequins/v1/m_h0_sh0_wt0_b0/front_rgb.png');
  assert.equal(remoteObjectMatches({ etag: `"${object.md5Hex}"` }, object), true);
  assert.equal(remoteObjectMatches({ sha256: object.sha256 }, object), true);
  assert.equal(remoteObjectMatches({ etag: '"different"', sha256: 'different' }, object), false);
});

test('--dry-run computes the exact inventory without making R2 calls', async () => {
  const plan = makePlan();
  const result = await runUpload({ plan, dryRun: true });

  assert.equal(result.objectCount, 1297);
  assert.equal(result.totalBytes, plan.reduce((total, object) => total + object.size, 0));
  assert.equal(result.uploadedObjects, 0);
});

test('skips checksum-matching objects, uploads a changed/missing key, and verifies five samples', async () => {
  const plan = makePlan();
  const absentKey = 'mannequins/v1/m_h0_sh0_wt0_b0/meta.json';
  const objects = new Map(plan.filter((object) => object.key !== absentKey).map((object) => [object.key, object]));
  const client = {
    listObjects: async () => [...objects.keys()],
    headObject: async (key) => {
      const object = objects.get(key);
      return object ? { etag: object.md5Hex, sha256: object.sha256 } : null;
    },
    putObject: async (object, body) => {
      assert.deepEqual(body, object.body);
      objects.set(object.key, object);
    },
    getObject: async (key) => objects.get(key).body,
  };

  const result = await runUpload({ plan, client, concurrency: 8 });

  assert.equal(result.uploadedObjects, 1);
  assert.equal(result.skippedObjects, 1296);
  assert.equal(result.objectCount, 1297);
  assert.deepEqual(result.verifiedSamples.map((sample) => sample.bucketId), sampleBuckets);
  assert.equal(result.verifiedSamples.length, 5);
});
