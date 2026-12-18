/** A selected studio model and a visual fit estimate, never a sizing guarantee. */
export type MannequinGenderModel = 'male';
export type MannequinBodyType = 'ectomorph' | 'average' | 'mesomorph' | 'endomorph' | 'hourglass' | 'pear';
export type MannequinViews = {
  frontUrl: string;
  left34Url: string;
  right34Url: string;
  sideUrl?: string | null;
  backUrl?: string | null;
};
export interface BodySpec3D {
  version: '3d_v1';
  source: 'manual' | 'mediapipe_cpu' | 'mediapipe_openrouter_vlm' | 'sam_3d_body_modal';
  genderModel: MannequinGenderModel;
  mannequinBucketId: string;
  bodyType: MannequinBodyType;
  ratios: Record<'shoulderToHip' | 'waistToHip' | 'torsoToLeg' | 'relativeMassIndex', number | null>;
  estimatedMeasurementsCm: Record<
    'heightCm' | 'shoulderWidthCm' | 'chestCm' | 'waistCm' | 'hipsCm' | 'inseamCm',
    number | null
  >;
  framing: 'full_body' | 'three_quarter_body' | 'upper_body';
  confidence: { overall: number; lowerBody: 'high' | 'medium' | 'low' };
  unknowns: string[];
  mannequinViews: { [K in keyof MannequinViews]: string | null };
  retainSourcePhoto: false;
  derivedAt: string;
  adjustedAt?: string;
}

export type MannequinSpec = BodySpec3D;

export type TryOnGarmentSlot = 'top' | 'layer' | 'bottom' | 'dress' | 'shoes' | 'accessory';

export type GarmentPhotoType = 'flat-lay' | 'model' | 'auto';

export type GarmentFitIntent = 'compression' | 'slim' | 'regular' | 'relaxed' | 'oversized';

export type TryOnAngle = 'front' | 'left34' | 'side' | 'back';
export type TryOnFitIntent = 'auto' | 'slim' | 'regular' | 'relaxed' | 'oversized';
export type TryOnTuckPolicy = 'auto' | 'tucked' | 'untucked';

export interface GarmentTryOnInput {
  id: string;
  name?: string;
  slot: TryOnGarmentSlot;
  /** HTTPS URL, data URI, or local asset URI (local paths allowed only in local harness) */
  imageUri: string;
  source?: 'user' | 'catalog';
  garmentPhotoType?: GarmentPhotoType;
  category?: string;
  subCategory?: string;
  fitIntent?: GarmentFitIntent;
  tuckPolicy?: TryOnTuckPolicy;
  sizeLabel?: string;
}

export interface MultiGarmentTryOnRequest {
  mannequinSpec: BodySpec3D;
  photoProcessingConsent: true;
  garments: GarmentTryOnInput[];
  numTimesteps?: number;
  angle?: TryOnAngle;
  fitIntent?: TryOnFitIntent;
  tuckPolicy?: TryOnTuckPolicy;
}

export interface MultiGarmentTryOnResult {
  success: true;
  resultUrl: string;
  resultImage: string;
  cacheHit: boolean;
  telemetry: {
    requestId: string;
    totalMs: number;
    passes: { category: string; elapsedMs: number }[];
    cacheLookupMs?: number;
  };
}

/** @deprecated Read-only metadata in older saved try-on responses. */
export interface GarmentPlacement {
  garmentId: string;
  slot: TryOnGarmentSlot;
  zIndex: number;
  /** Target bounding box in canvas pixels */
  targetBox: {
    x: number;
    y: number;
    width: number;
    height: number;
  };
  scaleX: number;
  scaleY: number;
  /** Aligned to mannequin shoulderTiltDeg for upper garments */
  rotationDeg: number;
  clippedBy?: string[];
  anchorConfidence: 'low' | 'medium' | 'high';
}
