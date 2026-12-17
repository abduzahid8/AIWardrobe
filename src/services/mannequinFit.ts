import type {
  BodySpec3D,
  MannequinGenderModel,
  MannequinBodyType,
  GarmentTryOnInput,
} from '../types/mannequin';

export const BUCKET_PATTERN = /^m_h([0-2])_sh([0-2])_wt([0-2])_b([0-3])$/;
const LEGACY_BUCKET_PATTERN = /^([mf])_h([0-2])_sh([0-2])_wt([0-2])_b([0-3])$/;

export type Fit = {
  genderModel: MannequinGenderModel;
  height: number;
  shoulders: number;
  taper: number;
  build: number;
};

export function coerceMaleBucketId(id: string): string {
  const parts = LEGACY_BUCKET_PATTERN.exec(id);
  if (!parts) return id;
  return `m_h${parts[2]}_sh${parts[3]}_wt${parts[4]}_b${parts[5]}`;
}

export function readFit(id: string): Fit {
  const parts = LEGACY_BUCKET_PATTERN.exec(id);
  if (!parts) throw new Error('Invalid mannequin bucket');
  // The bank indexes waist width. Increased taper means a narrower waist.
  return {
    genderModel: 'male',
    height: +parts[2],
    shoulders: +parts[3],
    taper: 2 - Number(parts[4]),
    build: +parts[5],
  };
}

export function bucketForFit(fit: Omit<Fit, 'genderModel'> & { genderModel?: MannequinGenderModel }): string {
  const { height, shoulders, taper, build } = fit;
  const id = [
    'm',
    'h' + height,
    'sh' + shoulders,
    'wt' + (2 - taper),
    'b' + build,
  ].join('_');
  if (!BUCKET_PATTERN.test(id)) throw new Error('Invalid mannequin dimensions');
  return id;
}

export function validSpec(spec?: BodySpec3D | null): spec is BodySpec3D {
  return (
    !!spec &&
    spec.version === '3d_v1' &&
    spec.retainSourcePhoto === false &&
    spec.genderModel === 'male' &&
    BUCKET_PATTERN.test(spec.mannequinBucketId) &&
    !!spec.estimatedMeasurementsCm &&
    !!spec.ratios &&
    Array.isArray(spec.unknowns) &&
    spec.unknowns.every((note) => typeof note === 'string') &&
    Number.isFinite(spec.confidence?.overall) &&
    spec.confidence.overall >= 0 &&
    spec.confidence.overall <= 1 &&
    ['low', 'medium', 'high'].includes(spec.confidence.lowerBody) &&
    !['photoBase64', 'photoUri', 'photoUrl', 'human_image'].some((key) => key in spec)
  );
}

/** Silently coerce legacy f_* / female specs to m_* / male on read so existing profiles never crash. */
export function coerceMaleSpec(spec?: BodySpec3D | null): BodySpec3D | null {
  if (!spec || typeof spec !== 'object') return null;
  if (validSpec(spec)) return spec;
  const raw = spec as BodySpec3D;
  if (typeof raw.mannequinBucketId !== 'string' || !LEGACY_BUCKET_PATTERN.test(raw.mannequinBucketId)) {
    return null;
  }
  const coerced: BodySpec3D = {
    ...raw,
    genderModel: 'male',
    mannequinBucketId: coerceMaleBucketId(raw.mannequinBucketId),
  };
  return validSpec(coerced) ? coerced : null;
}

const emptyViews = { frontUrl: null, left34Url: null, right34Url: null };

export function adjustFit(spec: BodySpec3D, patch: Partial<Fit>): BodySpec3D {
  const fit = { ...readFit(spec.mannequinBucketId), ...patch };
  const mannequinBucketId = bucketForFit(fit);
  if (mannequinBucketId === spec.mannequinBucketId) return spec;
  return {
    ...spec,
    mannequinBucketId,
    genderModel: fit.genderModel,
    adjustedAt: new Date().toISOString(),
    mannequinViews: emptyViews,
    retainSourcePhoto: false,
  };
}

export function manualSpec(
  _genderModel: MannequinGenderModel = 'male',
  bodyType: MannequinBodyType = 'average',
  height?: number
): BodySpec3D {
  const cm = height && height >= 80 && height <= 250 ? height : null;
  const mannequinBucketId = bucketForFit({
    genderModel: 'male',
    height: cm === null ? 1 : cm < 165 ? 0 : cm > 185 ? 2 : 1,
    shoulders: bodyType === 'pear' ? 0 : bodyType === 'mesomorph' ? 2 : 1,
    taper: bodyType === 'hourglass' ? 2 : bodyType === 'endomorph' ? 0 : 1,
    build: { ectomorph: 0, average: 1, mesomorph: 2, endomorph: 3, pear: 1, hourglass: 1 }[bodyType] ?? 1,
  });
  return {
    version: '3d_v1',
    source: 'manual',
    genderModel: 'male',
    mannequinBucketId,
    bodyType,
    ratios: { shoulderToHip: null, waistToHip: null, torsoToLeg: null, relativeMassIndex: null },
    estimatedMeasurementsCm: {
      heightCm: cm,
      shoulderWidthCm: null,
      chestCm: null,
      waistCm: null,
      hipsCm: null,
      inseamCm: null,
    },
    framing: 'full_body',
    confidence: { overall: 0, lowerBody: 'low' },
    unknowns: [],
    mannequinViews: emptyViews,
    retainSourcePhoto: false,
    derivedAt: new Date().toISOString(),
  };
}

const OUTFIT_SLOT_ORDER = ['bottom', 'top', 'layer', 'shoes'] as const;
const DRESS_SLOT_ORDER = ['dress', 'layer', 'shoes'] as const;

/** Emit up to 4 unique-slot passes in deterministic composition order. */
export function outfitPasses<T extends Pick<GarmentTryOnInput, 'slot'>>(items: T[]): T[] {
  const hasDress = items.some((item) => item.slot === 'dress');
  const order = hasDress ? DRESS_SLOT_ORDER : OUTFIT_SLOT_ORDER;
  const passes: T[] = [];
  for (const slot of order) {
    const match = items.find((item) => item.slot === slot);
    if (match) passes.push(match);
  }
  return passes;
}

export function toggleGarment<T extends Pick<GarmentTryOnInput, 'id' | 'slot'>>(
  items: T[],
  item: T
): T[] {
  if (items.some((g) => g.id === item.id)) {
    return outfitPasses(items.filter((g) => g.id !== item.id));
  }
  const next = items.filter((g) => {
    if (g.slot === item.slot) return false;
    if (item.slot === 'dress' && (g.slot === 'top' || g.slot === 'bottom')) return false;
    if ((item.slot === 'top' || item.slot === 'bottom') && g.slot === 'dress') return false;
    return true;
  });
  return outfitPasses([...next, item]);
}
