import { createHash } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { deriveBodyType } from './bodySpec3d.js';

const FEATURE_KEYS = [
  'torsoToLeg',
  'outerShoulderToHip',
  'outerWaistToHip',
  'torsoMassIndex',
];
const FEATURE_WEIGHTS = {
  torsoToLeg: 1,
  outerShoulderToHip: 1,
  outerWaistToHip: 1,
  torsoMassIndex: 1,
};
const DEFAULT_PARAMETERS_PATH = path.join(
  path.dirname(fileURLToPath(import.meta.url)),
  'bucket_parameters.json',
);

function isFiniteNumber(value) {
  return typeof value === 'number' && Number.isFinite(value);
}

function getObservedFeatures(observation) {
  const ratios = { ...(observation.ratios ?? {}), ...(observation.features ?? {}) };
  const values = {
    torsoToLeg: ratios.torsoToLeg,
    outerShoulderToHip: ratios.outerShoulderToHip ?? ratios.shoulderToHip,
    outerWaistToHip: ratios.outerWaistToHip ?? ratios.waistToHip,
    torsoMassIndex: ratios.torsoMassIndex,
  };
  return Object.fromEntries(
    Object.entries(values).filter(([, value]) => isFiniteNumber(value)),
  );
}

function chooseHeightTier(observation, parameterData) {
  const lowerBodyLow = observation.confidence?.lowerBody === 'low' ||
    observation.framing !== 'full_body';
  if (lowerBodyLow || !isFiniteNumber(observation.estimatedMeasurementsCm?.heightCm)) {
    return { tier: 1, fallback: true };
  }
  const tiers = new Map();
  for (const bucket of parameterData.buckets) {
    const match = /^[mf]_h([0-2])_/.exec(bucket.id);
    if (!match || !isFiniteNumber(bucket.deform?.heightScale)) continue;
    const tier = Number(match[1]);
    const scales = tiers.get(tier) ?? [];
    scales.push(bucket.deform.heightScale);
    tiers.set(tier, scales);
  }
  const median = (values) => {
    const sorted = [...values].sort((a, b) => a - b);
    return sorted[Math.floor(sorted.length / 2)];
  };
  const referenceHeights = parameterData.buckets
    .filter((bucket) => /^([mf])_h1_/.test(bucket.id) &&
      isFiniteNumber(bucket.bounds?.height) &&
      isFiniteNumber(bucket.deform?.heightScale) &&
      bucket.deform.heightScale > 0)
    .map((bucket) => bucket.bounds.height / bucket.deform.heightScale * 100);
  if (!referenceHeights.length || !tiers.size) {
    throw new Error('Calibrated bucket parameters lack a physical height reference');
  }
  const referenceHeightCm = median(referenceHeights);
  const targetScale = observation.estimatedMeasurementsCm.heightCm / referenceHeightCm;
  const heightScales = [...tiers.entries()].map(([tier, scales]) => ({
    tier,
    scale: median(scales),
  }));
  const nearest = heightScales.reduce((best, candidate) =>
    Math.abs(candidate.scale - targetScale) < Math.abs(best.scale - targetScale)
      ? candidate
      : best,
  );
  return { tier: nearest.tier, fallback: false };
}

function candidateDistance(features, candidate, calibration) {
  let weightedSquareSum = 0;
  let totalWeight = 0;
  for (const key of FEATURE_KEYS) {
    if (!isFiniteNumber(features[key]) || !isFiniteNumber(candidate.features?.[key])) continue;
    const stats = calibration.byGender[candidate.gender]?.[key];
    if (!stats || !isFiniteNumber(stats.std) || stats.std <= 1e-8) continue;
    const z = (features[key] - candidate.features[key]) / stats.std;
    const weight = FEATURE_WEIGHTS[key];
    weightedSquareSum += z * z * weight;
    totalWeight += weight;
  }
  if (totalWeight === 0) return null;
  return Math.sqrt(weightedSquareSum / totalWeight);
}

export function mapToMannequinBucket(observation, parameterData) {
  if (!observation || !parameterData || parameterData.schemaVersion !== 'mannequin-bucket-parameters/v2') {
    throw new TypeError('Expected BodySpec3D observation and calibrated bucket parameter data');
  }
  const genderModel = observation.genderModel;
  if (!['male', 'female'].includes(genderModel)) {
    throw new TypeError('genderModel must be explicitly supplied as male or female');
  }
  const features = getObservedFeatures(observation);
  if (Object.keys(features).length === 0) {
    throw new TypeError('At least one calibrated observable ratio is required');
  }
  const { tier: heightTier, fallback: heightTierFallback } =
    chooseHeightTier(observation, parameterData);
  const candidates = parameterData.buckets.filter((bucket) =>
    bucket.gender === genderModel &&
    new RegExp(`^[mf]_h${heightTier}_`).test(bucket.id),
  );
  if (candidates.length === 0) throw new Error(`No calibrated buckets for ${genderModel} h${heightTier}`);

  const ranked = candidates
    .map((bucket) => ({
      bucket,
      distance: candidateDistance(features, bucket, parameterData.calibration),
    }))
    .filter((entry) => entry.distance !== null)
    .sort((left, right) =>
      left.distance - right.distance || left.bucket.id.localeCompare(right.bucket.id),
    );
  if (ranked.length === 0) {
    throw new Error(`No comparable calibrated features for ${genderModel} h${heightTier}`);
  }

  const best = ranked[0];
  const second = ranked[1];
  const separation = second ? Math.max(0, second.distance - best.distance) : 0;
  const massStats = parameterData.calibration.byGender[genderModel].torsoMassIndex;
  const massZ = isFiniteNumber(features.torsoMassIndex) && massStats.std > 0
    ? (features.torsoMassIndex - massStats.mean) / massStats.std
    : 0;
  const relativeMassIndex = Number((1 / (1 + Math.exp(-massZ / 1.7))).toFixed(4));
  const fit = Math.exp(-best.distance / 4);
  const confidence = Math.max(0, Math.min(1, fit * (0.65 + Math.min(separation, 0.7))));
  const unknowns = [...(observation.unknowns ?? [])];
  const shapeRatiosReliable = observation.framing === 'full_body' &&
    observation.confidence?.lowerBody !== 'low';
  if (heightTierFallback && !unknowns.some((item) => item.includes('height tier'))) {
    unknowns.push('Height tier uses neutral h1 because physical height is unavailable or lower-body framing is incomplete');
  }

  return {
    mannequinBucketId: best.bucket.id,
    genderModel,
    confidence: Number(confidence.toFixed(4)),
    distance: Number(best.distance.toFixed(4)),
    heightTier: `h${heightTier}`,
    heightTierFallback,
    bodyType: deriveBodyType(
      relativeMassIndex,
      shapeRatiosReliable ? features.outerShoulderToHip : null,
      shapeRatiosReliable ? features.outerWaistToHip : null,
      parameterData.calibration.byGender[genderModel],
    ),
    relativeMassIndex,
    unknowns,
    calibrationVersion: parameterData.calibration.version,
    bucketFingerprint: createHash('sha256')
      .update(`${best.bucket.id}:${JSON.stringify(best.bucket.features)}`)
      .digest('hex'),
    alternatives: ranked.slice(1, 4).map(({ bucket, distance }) => ({
      mannequinBucketId: bucket.id,
      distance: Number(distance.toFixed(4)),
    })),
  };
}

export function loadBucketParameters(filePath = DEFAULT_PARAMETERS_PATH) {
  const parameterData = JSON.parse(fs.readFileSync(filePath, 'utf8'));
  if (
    parameterData.schemaVersion !== 'mannequin-bucket-parameters/v2' ||
    parameterData.bucketCount !== 216 ||
    parameterData.buckets?.length !== 216 ||
    parameterData.calibration?.version !== 'bank-observable-ratios/v1' ||
    !parameterData.calibration.byGender
  ) {
    throw new Error('Stage 1 requires a complete bank-calibrated bucket parameter export');
  }
  return parameterData;
}
