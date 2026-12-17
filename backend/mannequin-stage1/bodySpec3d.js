export const BODY_SPEC_VERSION = '3d_v1';
export const VALID_GENDER_MODELS = ['male', 'female'];
export const VALID_FRAMING = ['full_body', 'three_quarter_body', 'upper_body'];
export const VALID_CONFIDENCE = ['low', 'medium', 'high'];
export const VALID_BODY_TYPES = ['ectomorph', 'average', 'mesomorph', 'endomorph', 'hourglass', 'pear'];
export const VALID_BODY_SPEC_SOURCES = ['manual', 'mediapipe_cpu', 'mediapipe_openrouter_vlm', 'sam_3d_body_modal'];

const RATIO_KEYS = ['shoulderToHip', 'waistToHip', 'torsoToLeg', 'relativeMassIndex'];
const MEASUREMENT_KEYS = ['heightCm', 'shoulderWidthCm', 'chestCm', 'waistCm', 'hipsCm', 'inseamCm'];

export function isBodySpec3D(value) {
  if (!value || typeof value !== 'object' || value.version !== BODY_SPEC_VERSION) return false;
  if (!VALID_BODY_SPEC_SOURCES.includes(value.source)) return false;
  if (!VALID_GENDER_MODELS.includes(value.genderModel) || !VALID_BODY_TYPES.includes(value.bodyType)) return false;
  if (!value.ratios || !RATIO_KEYS.every((key) => value.ratios[key] === null || Number.isFinite(value.ratios[key]))) return false;
  if (!value.estimatedMeasurementsCm || !MEASUREMENT_KEYS.every((key) =>
    value.estimatedMeasurementsCm[key] === null || Number.isFinite(value.estimatedMeasurementsCm[key]))) return false;
  const { heightCm, ...measurements } = value.estimatedMeasurementsCm;
  if (heightCm !== null && (heightCm < 80 || heightCm > 250)) return false;
  if (Object.values(measurements).some((measurement) => measurement !== null && (measurement < 0 || measurement > 300))) return false;
  if (value.ratios.relativeMassIndex !== null &&
      (value.ratios.relativeMassIndex < 0 || value.ratios.relativeMassIndex > 1)) return false;
  if (!VALID_FRAMING.includes(value.framing)) return false;
  if (!value.confidence || !Number.isFinite(value.confidence.overall) ||
      value.confidence.overall < 0 || value.confidence.overall > 1 ||
      !VALID_CONFIDENCE.includes(value.confidence.lowerBody)) return false;
  if (typeof value.mannequinBucketId !== 'string' || value.retainSourcePhoto !== false) return false;
  if (!/^[mf]_h[0-2]_sh[0-2]_wt[0-2]_b[0-3]$/.test(value.mannequinBucketId) ||
      value.mannequinBucketId[0] !== value.genderModel[0]) return false;
  if (['photoBase64', 'photoUrl', 'photoUri', 'human_image'].some(key => key in value)) return false;
  return Array.isArray(value.unknowns) && value.unknowns.every((item) => typeof item === 'string') &&
    value.mannequinViews &&
    ['frontUrl', 'left34Url', 'right34Url'].every((key) =>
      value.mannequinViews[key] === null || typeof value.mannequinViews[key] === 'string');
}

export function confidenceLabel(value) {
  if (value >= 0.75) return 'high';
  if (value >= 0.45) return 'medium';
  return 'low';
}

export function deriveBodyType(relativeMassIndex, shoulderToHip, waistToHip, calibration = null) {
  const shoulderStats = calibration?.outerShoulderToHip;
  const waistStats = calibration?.outerWaistToHip;
  if (
    Number.isFinite(shoulderToHip) &&
    Number.isFinite(waistToHip) &&
    Number.isFinite(shoulderStats?.mean) &&
    Number.isFinite(shoulderStats?.std) &&
    shoulderStats.std > 0 &&
    Number.isFinite(waistStats?.mean) &&
    Number.isFinite(waistStats?.std) &&
    waistStats.std > 0
  ) {
    const shoulderZ = (shoulderToHip - shoulderStats.mean) / shoulderStats.std;
    const waistZ = (waistToHip - waistStats.mean) / waistStats.std;
    if (shoulderZ >= 0.5 && waistZ <= -0.5) return 'hourglass';
    if (shoulderZ <= -0.5 && waistZ <= -0.3) return 'pear';
  } else if (Number.isFinite(shoulderToHip) && Number.isFinite(waistToHip)) {
    if (shoulderToHip >= 1.02 && waistToHip <= 0.78) return 'hourglass';
    if (shoulderToHip <= 0.9 && waistToHip <= 0.9) return 'pear';
  }
  if (Number.isFinite(relativeMassIndex)) {
    if (relativeMassIndex < 0.24) return 'ectomorph';
    if (relativeMassIndex < 0.48) return 'average';
    if (relativeMassIndex < 0.72) return 'mesomorph';
    return 'endomorph';
  }
  return 'average';
}
