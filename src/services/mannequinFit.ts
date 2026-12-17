import type {
  BodySpec3D,
  MannequinGenderModel,
  MannequinBodyType,
  GarmentTryOnInput,
} from '../types/mannequin';

export const BUCKET_PATTERN = /^([mf])_h([0-2])_sh([0-2])_wt([0-2])_b([0-3])$/;
export type Fit = {
  genderModel: MannequinGenderModel;
  height: number;
  shoulders: number;
  taper: number;
  build: number;
};

export function readFit(id: string): Fit {
  const parts = BUCKET_PATTERN.exec(id);
  if (!parts) throw new Error('Invalid mannequin bucket');
  // The bank indexes waist width. Increased taper means a narrower waist.
  return {
    genderModel: parts[1] === 'f' ? 'female' : 'male',
    height: +parts[2],
    shoulders: +parts[3],
    taper: 2 - Number(parts[4]),
    build: +parts[5],
  };
}

export function bucketForFit(fit: Fit): string {
  const { genderModel, height, shoulders, taper, build } = fit;
  const id = [
    genderModel === 'female' ? 'f' : 'm',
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
    BUCKET_PATTERN.test(spec.mannequinBucketId) &&
    readFit(spec.mannequinBucketId).genderModel === spec.genderModel &&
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
  genderModel: MannequinGenderModel = 'male',
  bodyType: MannequinBodyType = 'average',
  height?: number
): BodySpec3D {
  const cm = height && height >= 80 && height <= 250 ? height : null;
  const mannequinBucketId = bucketForFit({
    genderModel,
    height: cm === null ? 1 : cm < 165 ? 0 : cm > 185 ? 2 : 1,
    shoulders: bodyType === 'pear' ? 0 : bodyType === 'mesomorph' ? 2 : 1,
    taper: bodyType === 'hourglass' ? 2 : bodyType === 'endomorph' ? 0 : 1,
    build: { ectomorph: 0, average: 1, mesomorph: 2, endomorph: 3, pear: 1, hourglass: 1 }[bodyType] ?? 1,
  });
  return {
    version: '3d_v1',
    source: 'manual',
    genderModel,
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

// For brought-in looks an outer layer wins. For manual selections the latest tap wins.
export function outfitPasses<T extends Pick<GarmentTryOnInput, 'slot'>>(items: T[]): T[] {
  const dress = items.find((item) => item.slot === 'dress');
  if (dress) return [dress];
  const top = items.find((item) => item.slot === 'layer') ?? items.find((item) => item.slot === 'top');
  const bottom = items.find((item) => item.slot === 'bottom');
  return [...(bottom ? [bottom] : []), ...(top ? [top] : [])];
}

export function toggleGarment<T extends Pick<GarmentTryOnInput, 'id' | 'slot'>>(
  items: T[],
  item: T,
  single: boolean
): T[] {
  if (items.some((g) => g.id === item.id)) return items.filter((g) => g.id !== item.id);
  if (single || item.slot === 'dress') return outfitPasses([item]);
  const other = items.filter((g) => g.slot !== 'dress' && (g.slot === 'bottom') !== (item.slot === 'bottom'));
  return outfitPasses([...other, item]);
}
