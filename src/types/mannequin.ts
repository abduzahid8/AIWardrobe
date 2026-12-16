/**
 * Canonical Mannequin Specification & Multi-Item Try-On Contracts (R1 & R2)
 *
 * Shared across backend derivation/rendering and mobile client preview.
 */

export type MannequinBodyType =
  | 'ectomorph'
  | 'average'
  | 'mesomorph'
  | 'endomorph'
  | 'hourglass'
  | 'pear';

export type MannequinPoseType =
  | 'front_standing'
  | 'three_quarter'
  | 'relaxed_asymmetric'
  | 'upper_body_only'
  | 'unknown';

export type MannequinFraming =
  | 'full_body'
  | 'three_quarter_body'
  | 'upper_body'
  | 'unknown';

export type MannequinConfidenceLevel = 'high' | 'medium' | 'low';

export type MannequinGenderPresentation = 'male' | 'female' | 'neutral';

export interface NormalizedPoint {
  /** Normalized horizontal coordinate [0..1] of canvas width */
  x: number;
  /** Normalized vertical coordinate [0..1] of canvas height */
  y: number;
}

export interface MannequinLandmarks {
  crown: NormalizedPoint;
  chin: NormalizedPoint;
  neckBase: NormalizedPoint;
  leftShoulder: NormalizedPoint;
  rightShoulder: NormalizedPoint;
  chestCenter: NormalizedPoint;
  leftWaist: NormalizedPoint;
  rightWaist: NormalizedPoint;
  leftHip: NormalizedPoint;
  rightHip: NormalizedPoint;
  pelvisCenter: NormalizedPoint;
  leftElbow: NormalizedPoint;
  rightElbow: NormalizedPoint;
  leftWrist: NormalizedPoint;
  rightWrist: NormalizedPoint;
  leftKnee: NormalizedPoint;
  rightKnee: NormalizedPoint;
  leftAnkle: NormalizedPoint;
  rightAnkle: NormalizedPoint;
  leftFoot: NormalizedPoint;
  rightFoot: NormalizedPoint;
}

export interface MannequinProportions {
  /** Total figure bounding box aspect ratio (width / height) */
  silhouetteAspectRatio: number;
  /** Normalized widths as fractions of total figure height (0..1) */
  shoulderWidthRatio: number;
  chestWidthRatio: number;
  waistWidthRatio: number;
  hipWidthRatio: number;
  thighWidthRatio: number;
  headHeightRatio: number;
  torsoLengthRatio: number;
  legLengthRatio: number;
  armLengthRatio: number;
  /** Derived dimensionless ratios */
  shoulderToHipRatio: number;
  waistToHipRatio: number;
  /** Tilt of shoulder line in degrees (-25..+25) */
  shoulderTiltDeg: number;
}

export interface MannequinAppearance {
  skinToneHex: string;
  skinShadowHex: string;
  skinHighlightHex: string;
  undertone: 'warm' | 'cool' | 'neutral';
  /** 0..255 normalized mean subject luminance */
  lightingLuma: number;
}

export interface MannequinMeasurementsCm {
  heightCm: number;
  shoulderWidthCm: number;
  chestCm: number;
  waistCm: number;
  hipsCm: number;
  torsoLengthCm: number;
  armLengthCm: number;
  inseamCm: number;
  thighCm: number;
}

export interface MannequinSpec {
  schemaVersion: 'mannequin-spec/v1';
  id: string;
  sourcePhotoSha256: string;
  derivationMethod: 'cv_silhouette_v1' | 'cv_plus_vlm_v1' | 'fallback_default';
  canvasWidth: number;
  canvasHeight: number;
  genderPresentation: MannequinGenderPresentation;
  bodyType: MannequinBodyType;
  pose: {
    type: MannequinPoseType;
    framing: MannequinFraming;
    /** 0 = straight front */
    facingAngleDeg: number;
  };
  proportions: MannequinProportions;
  landmarks: MannequinLandmarks;
  appearance: MannequinAppearance;
  estimatedMeasurementsCm: MannequinMeasurementsCm;
  confidence: {
    overall: MannequinConfidenceLevel;
    /** 0..1 */
    score: number;
    perZone: {
      shoulders: MannequinConfidenceLevel;
      torso: MannequinConfidenceLevel;
      waistHips: MannequinConfidenceLevel;
      legs: MannequinConfidenceLevel;
      skinTone: MannequinConfidenceLevel;
    };
  };
  unknowns: string[];
  /** ISO-8601 */
  derivedAt: string;
}

export type TryOnGarmentSlot =
  | 'top'
  | 'layer'
  | 'bottom'
  | 'dress'
  | 'shoes'
  | 'accessory';

export type GarmentFitIntent =
  | 'compression'
  | 'slim'
  | 'regular'
  | 'relaxed'
  | 'oversized';

export interface GarmentTryOnInput {
  id: string;
  name?: string;
  slot: TryOnGarmentSlot;
  /** HTTPS URL, data URI, or local asset URI (local paths allowed only in local harness) */
  imageUri: string;
  category?: string;
  subCategory?: string;
  fitIntent?: GarmentFitIntent;
  tuckPolicy?: 'auto' | 'tucked' | 'untucked';
  sizeLabel?: string;
}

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
  anchorConfidence: MannequinConfidenceLevel;
}

export interface MultiGarmentTryOnRequest {
  mannequinSpec: MannequinSpec;
  /** 1..6 items; deduplicated by slot (except multiple accessories) */
  garments: GarmentTryOnInput[];
  outputWidth?: number;
  outputHeight?: number;
  includePlacements?: boolean;
}

export interface MultiGarmentTryOnResult {
  success: true;
  /** data:image/png;base64,... */
  resultImage: string;
  mannequinId: string;
  width: number;
  height: number;
  zOrder: TryOnGarmentSlot[];
  placements: GarmentPlacement[];
  diagnostics: {
    cacheHits: {
      mannequin: boolean;
      garments: number;
    };
    timingsMs: {
      mannequinRender: number;
      garmentPrep: number;
      composite: number;
      total: number;
    };
    warnings: string[];
  };
}

export interface DeriveMannequinRequest {
  photoBase64?: string;
  photoUrl?: string;
  heightCm?: number;
  gender?: 'male' | 'female' | 'other' | 'prefer_not_to_say';
  useVlmRefinement?: boolean;
}

export interface DeriveMannequinResponse {
  success: true;
  mannequinSpec: MannequinSpec;
  cached: boolean;
  elapsedMs: number;
}
