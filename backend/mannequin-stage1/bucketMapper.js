import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { VALID_GENDER_MODELS } from './bodySpec3d.js';

const DEFAULT_PARAMETERS_PATH = path.join(path.dirname(fileURLToPath(import.meta.url)), 'bucket_parameters.json');

export function loadBucketParameters(filePath = DEFAULT_PARAMETERS_PATH) {
  const parsed = JSON.parse(fs.readFileSync(filePath, 'utf8'));
  if (parsed.schemaVersion !== 'mannequin-bucket-parameters/v1' ||
      parsed.bucketCount !== 216 || !Array.isArray(parsed.buckets) || parsed.buckets.length !== 216) {
    throw new Error('Invalid mannequin bucket parameter manifest');
  }
  return parsed.buckets;
}

function candidateFeatures(bucket) {
  const d = bucket.deform;
  const bulk = 0.3 * d.waistX + 0.25 * d.hipX + 0.2 * d.thighX +
    0.15 * d.armScale + 0.1 * d.chestX;
  return {
    heightRatio: d.heightScale,
    shoulderToHip: (d.shoulderX * d.chestX) / d.hipX,
    waistToHip: d.waistX / d.hipX,
    relativeMassIndex: bulk,
  };
}

function getRange(buckets, feature) {
  const values = buckets.map((bucket) => candidateFeatures(bucket)[feature]);
  return { min: Math.min(...values), max: Math.max(...values) };
}

function buildTargetFeatures(observation, buckets) {
  const target = {};
  for (const feature of ['shoulderToHip', 'waistToHip']) {
    if (Number.isFinite(observation.ratios?.[feature])) target[feature] = observation.ratios[feature];
  }

  if (Number.isFinite(observation.ratios?.relativeMassIndex)) {
    const range = getRange(buckets, 'relativeMassIndex');
    target.relativeMassIndex = range.min +
      Math.max(0, Math.min(1, observation.ratios.relativeMassIndex)) * (range.max - range.min);
  }
  if (Number.isFinite(observation.heightCm)) {
    target.heightRatio = Math.max(0.91, Math.min(1.08, observation.heightCm / 170));
  }
  return target;
}

function confidenceFor(distance, margin, observation) {
  const fit = Math.max(0, Math.min(1, 1 - distance / 0.65));
  const separation = Math.max(0, Math.min(1, margin / 0.18));
  const evidence = Math.max(0, Math.min(1,
    0.45 * (observation.poseQuality ?? 0) +
    0.35 * (observation.segmentationQuality ?? 0) +
    0.2 * (observation.confidence?.overall ?? 0)));
  return Math.round((0.7 * fit + 0.3 * separation) * evidence * 1000) / 1000;
}

export function mapToMannequinBucket(observation, genderModel, buckets = loadBucketParameters()) {
  if (!VALID_GENDER_MODELS.includes(genderModel)) {
    throw new TypeError('genderModel must be explicitly selected as male or female');
  }
  const candidates = buckets.filter((bucket) => bucket.gender === genderModel);
  if (!candidates.length) throw new Error(`No mannequin buckets for genderModel=${genderModel}`);

  const targets = buildTargetFeatures(observation, candidates);
  const weights = {
    heightRatio: 0.1,
    shoulderToHip: 0.34,
    waistToHip: 0.34,
    relativeMassIndex: 0.22,
  };
  const scored = candidates.map((bucket) => {
    const features = candidateFeatures(bucket);
    let weightedError = 0;
    let totalWeight = 0;
    for (const [feature, target] of Object.entries(targets)) {
      if (!Number.isFinite(target)) continue;
      const { min, max } = getRange(candidates, feature);
      const span = max - min || 1;
      const weight = weights[feature];
      weightedError += weight * ((target - features[feature]) / span) ** 2;
      totalWeight += weight;
    }
    return {
      bucket,
      distance: totalWeight ? Math.sqrt(weightedError / totalWeight) : 1,
    };
  }).sort((a, b) => a.distance - b.distance || a.bucket.id.localeCompare(b.bucket.id));

  const best = scored[0];
  const second = scored[1] || best;
  return {
    mannequinBucketId: best.bucket.id,
    distance: Math.round(best.distance * 1000) / 1000,
    confidence: confidenceFor(best.distance, second.distance - best.distance, observation),
    runnerUpBucketId: second.bucket.id,
    genderModel,
  };
}
