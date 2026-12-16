/**
 * MannequinCanvas.tsx — Instant 60fps Parametric Anatomical Mannequin & Multi-Item Layering Preview (R1, R2, R3)
 *
 * Renders:
 *   1. Articulated parametric SVG silhouette (`react-native-svg`) driven directly by
 *      `MannequinSpec.landmarks`, `proportions`, `bodyType`, `genderPresentation`, and `appearance`.
 *   2. Multi-garment overlays in strict anatomical z-order (`shoes` -> `bottom` -> `top`/`dress` -> `layer` -> `accessory`)
 *      positioned & scaled to the mannequin's derived landmarks via `MediaImage`.
 *   3. Optional high-resolution server composite (`compositeUri` from `/api/tryon/render`) via `MediaImage`,
 *      with automatic fallback to the interactive parametric canvas on error or toggle.
 *
 * Media Boundary Compliance:
 *   - Imports `Image` exclusively from `./MediaImage` (never from `react-native`, `expo-image`, or `react-native-svg`).
 */

import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Animated, StyleProp, StyleSheet, Text, View, ViewStyle } from 'react-native';
import Svg, {
  Circle,
  Defs,
  Ellipse,
  G,
  LinearGradient,
  Path,
  RadialGradient,
  Rect,
  Stop,
} from 'react-native-svg';
import { Image as MediaImage } from './MediaImage';
import { buildOfflineFallbackMannequinSpec } from '../services/mannequinService';
import type {
  GarmentFitIntent,
  MannequinSpec,
  NormalizedPoint,
  TryOnGarmentSlot,
} from '../types/mannequin';

export interface MannequinCanvasGarment {
  id: string;
  name?: string;
  slot: TryOnGarmentSlot;
  /** Supports remote/data/file URIs and bundled numeric `require(...)` asset IDs */
  imageUri?: string | number;
  category?: string;
  subCategory?: string;
  fitIntent?: GarmentFitIntent;
  tuckPolicy?: 'auto' | 'tucked' | 'untucked';
  placeholderColor?: string;
}

export interface MannequinCanvasProps {
  mannequinSpec?: MannequinSpec | null;
  garments?: MannequinCanvasGarment[];
  /** Optional high-res composite data/HTTPS URI returned by `/api/tryon/render` */
  compositeUri?: string | null;
  /** Whether to show `compositeUri` when available (default: true). Toggle false to inspect live SVG layers. */
  showComposite?: boolean;
  width?: number;
  height?: number;
  style?: StyleProp<ViewStyle>;
  testID?: string;
  showLandmarks?: boolean;
  emptyLabel?: string;
}

const DEFAULT_WIDTH = 270;
const DEFAULT_HEIGHT = 360;

const FIT_INTENT_EASE: Record<GarmentFitIntent, number> = {
  compression: 0.94,
  slim: 0.98,
  regular: 1.04,
  relaxed: 1.11,
  oversized: 1.20,
};

const SLOT_ORDER: Record<TryOnGarmentSlot, number> = {
  shoes: 0,
  top: 1,
  bottom: 2,
  dress: 3,
  layer: 4,
  accessory: 5,
};

const SLOT_PLACEHOLDER_COLORS: Record<TryOnGarmentSlot, string> = {
  shoes: '#E8DAEF',
  bottom: '#D5DBDB',
  top: '#D6EAF8',
  dress: '#F5CBA7',
  layer: '#D5E8D4',
  accessory: '#FAD7A0',
};

function clamp(v: number, min: number, max: number): number {
  const effectiveMin = Math.min(min, max);
  return Math.max(effectiveMin, Math.min(max, v));
}

function round1(v: number): number {
  return Math.round(v * 10) / 10;
}

function sanitizeHex(hex: string | undefined, fallback: string): string {
  if (typeof hex === 'string' && /^#[0-9a-fA-F]{6}$/.test(hex.trim())) {
    return hex.trim().toUpperCase();
  }
  return fallback;
}

function parseHexRgb(hex: string): [number, number, number] {
  const clean = hex.replace('#', '');
  return [
    parseInt(clean.slice(0, 2), 16),
    parseInt(clean.slice(2, 4), 16),
    parseInt(clean.slice(4, 6), 16),
  ];
}

function rgbToHex(r: number, g: number, b: number): string {
  const toByte = (v: number) => Math.round(clamp(v, 0, 255)).toString(16).padStart(2, '0');
  return `#${toByte(r)}${toByte(g)}${toByte(b)}`.toUpperCase();
}

function mixHex(hexA: string, hexB: string, weightB: number): string {
  const [ar, ag, ab] = parseHexRgb(hexA);
  const [br, bg, bb] = parseHexRgb(hexB);
  const t = clamp(weightB, 0, 1);
  return rgbToHex(ar + (br - ar) * t, ag + (bg - ag) * t, ab + (bb - ab) * t);
}

function pt(normPt: NormalizedPoint | undefined, W: number, H: number, fallbackX = 0.5, fallbackY = 0.5) {
  const nx = Number.isFinite(normPt?.x) ? clamp(normPt!.x, 0.02, 0.98) : fallbackX;
  const ny = Number.isFinite(normPt?.y) ? clamp(normPt!.y, 0.02, 0.98) : fallbackY;
  return { x: nx * W, y: ny * H };
}

interface ComputedLayer {
  garment: MannequinCanvasGarment;
  zIndex: number;
  left: number;
  top: number;
  width: number;
  height: number;
  clipHeight?: number;
  rotationDeg: number;
}

/**
 * Compute anatomical bounding boxes & z-order for each garment using the derived MannequinSpec.
 * Mirrors `computeGarmentPlacement` in `backend/api/services/mannequinRenderer.js`.
 */
export function computeCanvasGarmentLayers(
  garments: MannequinCanvasGarment[],
  spec: MannequinSpec,
  width: number,
  height: number,
): ComputedLayer[] {
  if (!Array.isArray(garments) || garments.length === 0) return [];

  // Deduplicate non-accessory slots (latest wins)
  const deduped: MannequinCanvasGarment[] = [];
  const seenSlots = new Map<TryOnGarmentSlot, number>();
  for (const g of garments) {
    if (!g || !g.slot) continue;
    if (g.slot === 'accessory') {
      deduped.push(g);
    } else if (seenSlots.has(g.slot)) {
      deduped[seenSlots.get(g.slot)!] = g;
    } else {
      seenSlots.set(g.slot, deduped.length);
      deduped.push(g);
    }
  }

  const hasDress = deduped.some((g) => g.slot === 'dress');
  const active = hasDress
    ? deduped.filter((g) => g.slot !== 'top' && g.slot !== 'bottom')
    : deduped;

  const hasBottom = active.some((g) => g.slot === 'bottom');
  const tuckedTopPresent = active.some((g) => g.slot === 'top' && g.tuckPolicy === 'tucked');

  const lm = spec.landmarks;
  const props = spec.proportions;

  const crown = pt(lm?.crown, width, height, 0.5, 0.06);
  const chin = pt(lm?.chin, width, height, 0.5, 0.185);
  const neckBase = pt(lm?.neckBase, width, height, 0.5, 0.215);
  const lSh = pt(lm?.leftShoulder, width, height, 0.35, 0.23);
  const rSh = pt(lm?.rightShoulder, width, height, 0.65, 0.23);
  const lWaist = pt(lm?.leftWaist, width, height, 0.40, 0.42);
  const rWaist = pt(lm?.rightWaist, width, height, 0.60, 0.42);
  const lHip = pt(lm?.leftHip, width, height, 0.37, 0.51);
  const rHip = pt(lm?.rightHip, width, height, 0.63, 0.51);
  const pelvis = pt(lm?.pelvisCenter, width, height, 0.5, 0.53);
  const lKnee = pt(lm?.leftKnee, width, height, 0.43, 0.73);
  const lAnk = pt(lm?.leftAnkle, width, height, 0.44, 0.90);
  const rAnk = pt(lm?.rightAnkle, width, height, 0.56, 0.90);
  const lFoot = pt(lm?.leftFoot, width, height, 0.43, 0.94);
  const rFoot = pt(lm?.rightFoot, width, height, 0.57, 0.94);

  const shoulderSpan = Math.max(width * 0.14, rSh.x - lSh.x);
  const waistSpan = Math.max(width * 0.11, rWaist.x - lWaist.x);
  const hipSpan = Math.max(width * 0.13, rHip.x - lHip.x);
  const shoulderCenterY = (lSh.y + rSh.y) / 2;
  const waistY = (lWaist.y + rWaist.y) / 2;
  const tiltDeg = clamp(Number(props?.shoulderTiltDeg) || 0, -25, 25);

  const layers: ComputedLayer[] = active.map((garment) => {
    const slot = garment.slot;
    const ease = FIT_INTENT_EASE[garment.fitIntent || 'regular'] || 1.04;
    const label = `${garment.category || ''} ${garment.subCategory || ''} ${garment.name || ''}`.toLowerCase();

    if (slot === 'shoes') {
      const stanceW = Math.max(width * 0.12, rFoot.x - lFoot.x + width * 0.09);
      const targetW = clamp(Math.round(stanceW * 1.15), Math.round(width * 0.16), Math.round(width * 0.48));
      const ankleToFloor = Math.max(height * 0.045, Math.max(lFoot.y, rFoot.y) - Math.min(lAnk.y, rAnk.y) + height * 0.02);
      const targetH = clamp(Math.round(Math.max(ankleToFloor, targetW * 0.52)), Math.round(height * 0.055), Math.round(height * 0.14));
      const x = clamp(Math.round((lFoot.x + rFoot.x) / 2 - targetW / 2), 0, width - targetW);
      const y = clamp(Math.round(Math.max(lFoot.y, rFoot.y) - targetH + height * 0.008), 0, height - targetH);
      return {
        garment,
        zIndex: 1,
        left: x,
        top: y,
        width: targetW,
        height: targetH,
        rotationDeg: 0,
      };
    }

    if (slot === 'bottom') {
      const isSkirt = /skirt/i.test(label);
      const desiredWaistW = Math.max(waistSpan * 1.14, hipSpan * 1.02) * ease;
      const targetW = clamp(Math.round(desiredWaistW * 1.24), Math.round(width * 0.20), Math.round(width * 0.72));
      const topY = Math.round(waistY - height * 0.006);
      const bottomTargetY = isSkirt
        ? Math.round(lKnee.y + height * 0.018)
        : Math.round(Math.min(lAnk.y, rAnk.y) + height * 0.014);
      const targetH = clamp(bottomTargetY - topY, Math.round(height * 0.16), height - topY - Math.round(height * 0.01));
      const x = clamp(Math.round(pelvis.x - targetW / 2), 0, width - targetW);
      const y = clamp(topY, 0, height - targetH);
      return {
        garment,
        zIndex: tuckedTopPresent ? 3 : 2,
        left: x,
        top: y,
        width: targetW,
        height: targetH,
        rotationDeg: 0,
      };
    }

    if (slot === 'top' || slot === 'layer' || slot === 'dress') {
      const isLayer = slot === 'layer';
      const isDress = slot === 'dress';
      const layerEase = isLayer ? 1.10 : 1.0;

      const chestPx = Math.max(shoulderSpan * 0.90, ((props?.chestWidthRatio || 0.21) * height * 0.89));
      const desiredTorsoW = Math.max(shoulderSpan * 1.02, chestPx * 1.08) * ease * layerEase;
      const maxTopW = Math.round(width * 0.86);
      const minTopW = Math.min(Math.round(shoulderSpan * 1.06), maxTopW);
      const targetW = clamp(
        Math.round(desiredTorsoW / 0.72),
        minTopW,
        maxTopW,
      );
      // Anchor collar cleanly at neckBase/clavicle so collars never collide into chin/head
      const safeCollarMinY = Math.round(chin.y + height * 0.014);
      const topY = clamp(Math.round(neckBase.y - height * 0.006), safeCollarMinY, Math.round(shoulderCenterY + height * 0.008));

      const isLongCoat = isLayer && /coat|trench|overcoat|parka|duster/.test(label);
      const isMaxiDress = isDress && /maxi|long|gown/.test(label);

      let hemY: number;
      let clipHeight: number | undefined;

      if (isDress) {
        hemY = isMaxiDress ? Math.round(lAnk.y - height * 0.02) : Math.round(lKnee.y + height * 0.01);
      } else if (isLayer) {
        hemY = isLongCoat ? Math.round(lKnee.y + height * 0.03) : Math.round(pelvis.y + height * 0.065);
      } else if (garment.tuckPolicy === 'tucked' && hasBottom) {
        hemY = Math.round(waistY + height * 0.025);
        clipHeight = Math.max(Math.round(height * 0.08), Math.round(waistY + height * 0.014 - topY));
      } else {
        hemY = Math.round(pelvis.y + height * 0.032);
      }

      const targetH = clamp(hemY - topY, Math.round(height * 0.14), Math.max(1, height - topY - Math.round(height * 0.01)));
      const x = clamp(Math.round(neckBase.x - targetW / 2), 0, Math.max(0, width - targetW));
      const y = clamp(topY, 0, Math.max(0, height - targetH));
      const zIndex = isLayer ? 4 : garment.tuckPolicy === 'tucked' && hasBottom ? 2 : 3;

      return {
        garment,
        zIndex,
        left: x,
        top: y,
        width: targetW,
        height: targetH,
        clipHeight,
        rotationDeg: Math.abs(tiltDeg) > 1.5 ? round1(tiltDeg) : 0,
      };
    }

    // Accessory: hat / scarf / belt / bag
    let targetW: number;
    let targetH: number;
    let x: number;
    let y: number;

    if (/hat|cap|beanie/.test(label)) {
      targetW = clamp(Math.round(shoulderSpan * 0.50), Math.round(width * 0.12), Math.round(width * 0.26));
      targetH = Math.round(targetW * 0.72);
      x = clamp(Math.round(crown.x - targetW / 2), 0, width - targetW);
      y = clamp(Math.round(crown.y - targetH * 0.45), 2, height - targetH);
    } else if (/scarf/.test(label)) {
      targetW = clamp(Math.round(shoulderSpan * 0.68), Math.round(width * 0.14), Math.round(width * 0.32));
      targetH = Math.round(targetW * 0.80);
      x = clamp(Math.round(neckBase.x - targetW / 2), 0, width - targetW);
      y = clamp(Math.round(neckBase.y - height * 0.012), 0, height - targetH);
    } else if (/belt/.test(label)) {
      targetW = clamp(Math.round(waistSpan * 1.15), Math.round(width * 0.14), Math.round(width * 0.34));
      targetH = clamp(Math.round(targetW * 0.24), Math.round(height * 0.02), Math.round(height * 0.055));
      x = clamp(Math.round(pelvis.x - targetW / 2), 0, width - targetW);
      y = clamp(Math.round(waistY - targetH / 2), 0, height - targetH);
    } else {
      targetW = clamp(Math.round(shoulderSpan * 0.48), Math.round(width * 0.12), Math.round(width * 0.26));
      targetH = Math.round(targetW * 1.15);
      x = clamp(Math.round(rHip.x + width * 0.015), 0, width - targetW);
      y = clamp(Math.round(pelvis.y - targetH * 0.25), 0, height - targetH);
    }

    return {
      garment,
      zIndex: 5,
      left: x,
      top: y,
      width: targetW,
      height: targetH,
      rotationDeg: 0,
    };
  });

  layers.sort((a, b) => {
    if (a.zIndex !== b.zIndex) return a.zIndex - b.zIndex;
    return (SLOT_ORDER[a.garment.slot] ?? 9) - (SLOT_ORDER[b.garment.slot] ?? 9);
  });

  return layers;
}

export interface MannequinAnatomy {
  skinBase: string;
  skinShadow: string;
  skinDeepShadow: string;
  skinHighlight: string;
  skinRim: string;
  shoulderSpan: number;
  headH: number;
  headCy: number;
  headRx: number;
  crown: { x: number; y: number };
  chin: { x: number; y: number };
  chestC: { x: number; y: number };
  footFloorY: number;
  leftFootX: number;
  rightFootX: number;
  ankleHalfW: number;
  /** Unified seamless continuous anatomical body silhouette (neck + shoulders + arms + hands + torso + pelvis + legs + feet) */
  bodySilhouettePath: string;
  torsoPath: string;
  leftArmPath: string;
  rightArmPath: string;
  leftLegPath: string;
  rightLegPath: string;
  headPath: string;
  neckPath: string;
  claviclePath: string;
  centerLinePath: string;
  chestContourPath: string;
  waistHollowPath: string;
  chinShadowPath: string;
  pelvisContourPath: string;
  landmarkPoints: Array<{ x: number; y: number }>;
}

/**
 * Pure anatomical geometry builder for the sculpted studio mannequin SVG.
 * Uses a single continuous closed cubic-Bezier body silhouette (zero shoulder/neck/crotch seams)
 * plus translucent volumetric form shading overlays.
 */
export function buildMannequinAnatomy(activeSpec: MannequinSpec, vbW = 768, vbH = 1024): MannequinAnatomy {
  const lm = activeSpec.landmarks;
  const props = activeSpec.proportions;
  const app = activeSpec.appearance;

  const skinBase = sanitizeHex(app?.skinToneHex, '#D8C8B8');
  const skinShadow = sanitizeHex(app?.skinShadowHex, '#B6A391');
  const skinHighlight = sanitizeHex(app?.skinHighlightHex, '#EADFD4');
  const skinDeepShadow = mixHex(skinShadow, '#2C211B', 0.22);
  const skinRim = mixHex(skinHighlight, '#FFFBF6', 0.36);

  const isFemale = activeSpec.genderPresentation === 'female';
  const isMale = activeSpec.genderPresentation === 'male';

  const crown = pt(lm?.crown, vbW, vbH, 0.5, 0.055);
  const rawChin = pt(lm?.chin, vbW, vbH, 0.5, 0.18);
  const rawNeckBase = pt(lm?.neckBase, vbW, vbH, 0.5, 0.222);
  const rawLSh = pt(lm?.leftShoulder, vbW, vbH, 0.35, 0.245);
  const rawRSh = pt(lm?.rightShoulder, vbW, vbH, 0.65, 0.245);
  const chestC = pt(lm?.chestCenter, vbW, vbH, 0.5, 0.33);
  const rawLWaist = pt(lm?.leftWaist, vbW, vbH, 0.40, 0.425);
  const rawRWaist = pt(lm?.rightWaist, vbW, vbH, 0.60, 0.425);
  const rawLHip = pt(lm?.leftHip, vbW, vbH, 0.37, 0.51);
  const rawRHip = pt(lm?.rightHip, vbW, vbH, 0.63, 0.51);
  const pelvis = pt(lm?.pelvisCenter, vbW, vbH, 0.5, 0.53);
  const rawLElb = pt(lm?.leftElbow, vbW, vbH, 0.30, 0.395);
  const rawRElb = pt(lm?.rightElbow, vbW, vbH, 0.70, 0.395);
  const rawLWri = pt(lm?.leftWrist, vbW, vbH, 0.285, 0.535);
  const rawRWri = pt(lm?.rightWrist, vbW, vbH, 0.715, 0.535);
  const lKnee = pt(lm?.leftKnee, vbW, vbH, 0.435, 0.73);
  const rKnee = pt(lm?.rightKnee, vbW, vbH, 0.565, 0.73);
  const lAnk = pt(lm?.leftAnkle, vbW, vbH, 0.445, 0.895);
  const rAnk = pt(lm?.rightAnkle, vbW, vbH, 0.555, 0.895);
  const lFoot = pt(lm?.leftFoot, vbW, vbH, 0.44, 0.945);
  const rFoot = pt(lm?.rightFoot, vbW, vbH, 0.56, 0.945);

  // Proportional cranial & graceful neck canon (~1/7.4 stature, matching server mannequinRenderer.js)
  const figureH = Math.max(vbH * 0.78, Math.max(lFoot.y, rFoot.y) - crown.y);
  const headH = clamp(rawChin.y - crown.y, figureH * 0.124, figureH * 0.145);
  const chin = { x: rawChin.x, y: crown.y + headH };
  const neckLen = clamp(rawNeckBase.y - chin.y, headH * (isFemale ? 0.30 : 0.26), headH * 0.42);
  const neckBase = { x: rawNeckBase.x, y: chin.y + neckLen };

  // Natural anatomical trapezius slope (~20-26 deg downward from neckBase to rounded deltoid)
  const trapDrop = clamp(headH * (isFemale ? 0.31 : 0.28), 30, 46);
  const avgShY = Math.max((rawLSh.y + rawRSh.y) / 2, neckBase.y + trapDrop);
  const maxTiltDy = vbH * 0.007;
  const rawDy = clamp((rawRSh.y - rawLSh.y) / 2, -maxTiltDy, maxTiltDy);
  const lSh = { x: rawLSh.x, y: avgShY - rawDy };
  const rSh = { x: rawRSh.x, y: avgShY + rawDy };

  const shoulderSpan = Math.max(76, rSh.x - lSh.x);
  const lWaist = { x: rawLWaist.x, y: Math.max(rawLWaist.y, avgShY + 125) };
  const rWaist = { x: rawRWaist.x, y: Math.max(rawRWaist.y, avgShY + 125) };
  const lHip = { x: rawLHip.x, y: Math.max(rawLHip.y, lWaist.y + 68) };
  const rHip = { x: rawRHip.x, y: Math.max(rawRHip.y, rWaist.y + 68) };

  const hipSpan = Math.max(66, rHip.x - lHip.x);
  const waistSpan = Math.max(52, rWaist.x - lWaist.x);
  const headRx = clamp(headH * (isFemale ? 0.378 : 0.392), vbW * 0.044, vbW * 0.078);
  const headCy = crown.y + headH * 0.45;
  const neckHalfW = clamp(
    Math.max(headRx * (isFemale ? 0.43 : 0.50), shoulderSpan * (isFemale ? 0.132 : 0.155)),
    15,
    31,
  );

  const bodyTypeChestBoost =
    activeSpec.bodyType === 'mesomorph'
      ? 1.03
      : activeSpec.bodyType === 'endomorph'
        ? 1.05
        : activeSpec.bodyType === 'ectomorph'
          ? 0.96
          : 1.0;

  const chestHalfW = clamp(
    (((props?.chestWidthRatio || 0.21) * vbH * 0.89) / 2) * bodyTypeChestBoost,
    shoulderSpan * 0.37,
    shoulderSpan * 0.47,
  );

  const limbScale =
    activeSpec.bodyType === 'endomorph'
      ? 1.12
      : activeSpec.bodyType === 'mesomorph'
        ? 1.06
        : activeSpec.bodyType === 'ectomorph'
          ? 0.87
          : 1.0;

  const armUpperR = clamp(shoulderSpan * 0.105 * limbScale, 11.5, 24);
  const armElbowR = clamp(armUpperR * 0.78, 9, 19.5);
  const armWristR = clamp(armUpperR * 0.58, 6.8, 14.5);
  const thighHalfW = clamp((((props?.thighWidthRatio || 0.10) * vbH * 0.89) / 2) * limbScale, 19, 50);
  const kneeHalfW = clamp(thighHalfW * 0.62, 13, 33);
  const calfHalfW = clamp(thighHalfW * 0.67, 14, 35);
  const ankleHalfW = clamp(thighHalfW * 0.36, 8.5, 19.5);

  // Axilla (armpit) coordinates seamlessly bridging inner arm and lateral ribcage (high, crisp anatomical fold)
  const axillaY = Math.min(chestC.y - 4, avgShY + armUpperR * 1.45 + 16);
  const lAxillaX = chestC.x - chestHalfW;
  const rAxillaX = chestC.x + chestHalfW;

  // Natural relaxed arm hang right beneath the deltoid (gentle hip clearance at wrist, never bowing elbows outward)
  const baseDeltoidOuterL = lSh.x - armUpperR * 0.52;
  const baseDeltoidOuterR = rSh.x + armUpperR * 0.52;
  const naturalElbL = baseDeltoidOuterL + armElbowR * 0.58;
  const naturalElbR = baseDeltoidOuterR - armElbowR * 0.58;
  const lElb = {
    x: clamp(Math.min(naturalElbL, lWaist.x - armElbowR * 1.48 - 6), 44, lAxillaX - armElbowR * 1.10),
    y: clamp(rawLElb.y, axillaY + 72, pelvis.y - 26),
  };
  const rElb = {
    x: clamp(Math.max(naturalElbR, rWaist.x + armElbowR * 1.48 + 6), rAxillaX + armElbowR * 1.10, vbW - 44),
    y: clamp(rawRElb.y, axillaY + 72, pelvis.y - 26),
  };

  // Rounded deltoid shoulder cap aligned smoothly above outer bicep/elbow (zero S-indent on endomorphs!)
  const lAcromionX = lSh.x + armUpperR * 0.40;
  const rAcromionX = rSh.x - armUpperR * 0.40;
  const lDeltoidOuterX = Math.min(baseDeltoidOuterL, lElb.x - armElbowR * 0.86);
  const rDeltoidOuterX = Math.max(baseDeltoidOuterR, rElb.x + armElbowR * 0.86);
  const lDeltoidOuterY = lSh.y + armUpperR * 1.55;
  const rDeltoidOuterY = rSh.y + armUpperR * 1.55;

  const lWri = {
    x: clamp(Math.min(lElb.x - 4, lHip.x - armWristR * 1.95 - 10), 34, lHip.x - armWristR * 1.45),
    y: clamp(rawLWri.y, lElb.y + 74, pelvis.y + 82),
  };
  const rWri = {
    x: clamp(Math.max(rElb.x + 4, rHip.x + armWristR * 1.95 + 10), rHip.x + armWristR * 1.45, vbW - 34),
    y: clamp(rawRWri.y, rElb.y + 74, pelvis.y + 82),
  };

  // Sculpted relaxed atelier hand dimensions (rounded palm + subtle thumb + soft fingertips — never spiky!)
  const handLen = clamp(headH * 0.54, 44, 62);
  const palmHalfW = clamp(armWristR * 1.14, 8.5, 16.5);

  const lElbOuterX = lElb.x - armElbowR * 0.92;
  const lElbInnerX = lElb.x + armElbowR * 0.86;
  const rElbOuterX = rElb.x + armElbowR * 0.92;
  const rElbInnerX = rElb.x - armElbowR * 0.86;

  const lWriOuterX = lWri.x - armWristR * 0.84;
  const lWriInnerX = lWri.x + armWristR * 0.80;
  const rWriOuterX = rWri.x + armWristR * 0.84;
  const rWriInnerX = rWri.x - armWristR * 0.80;

  // Natural anatomical leg & crotch geometry (ZERO flat crotch shelf; aligned with mannequinRenderer.js)
  const crotchY = clamp(pelvis.y + figureH * 0.022, Math.max(lHip.y, rHip.y) + 12, Math.min(lKnee.y, rKnee.y) - 36);
  const crotchHalfArch = clamp((hipSpan / 2) * (activeSpec.bodyType === 'endomorph' ? 0.036 : 0.048), 3.5, 10);

  const lKneeOuterX = lKnee.x - kneeHalfW;
  const lKneeInnerX = lKnee.x + kneeHalfW;
  const rKneeOuterX = rKnee.x + kneeHalfW;
  const rKneeInnerX = rKnee.x - kneeHalfW;

  const lCalfY = lKnee.y + (lAnk.y - lKnee.y) * 0.32;
  const rCalfY = rKnee.y + (rAnk.y - rKnee.y) * 0.32;
  const lCalfOuterX = lKnee.x - calfHalfW * 1.04;
  const lCalfInnerX = lKnee.x + calfHalfW * 0.90;
  const rCalfOuterX = rKnee.x + calfHalfW * 1.04;
  const rCalfInnerX = rKnee.x - calfHalfW * 0.90;

  const lAnkOuterX = lAnk.x - ankleHalfW;
  const lAnkInnerX = lAnk.x + ankleHalfW;
  const rAnkOuterX = rAnk.x + ankleHalfW;
  const rAnkInnerX = rAnk.x - ankleHalfW;

  const lFootOuterX = lFoot.x - ankleHalfW * 1.24;
  const lFootInnerX = lFoot.x + ankleHalfW * 0.92;
  const lFootMidX = lFoot.x - ankleHalfW * 0.14;
  const rFootOuterX = rFoot.x + ankleHalfW * 1.24;
  const rFootInnerX = rFoot.x - ankleHalfW * 0.92;
  const rFootMidX = rFoot.x + ankleHalfW * 0.14;

  // Neck anchor coordinates (top tucked gracefully beneath jawline)
  const neckTopY = chin.y - headH * 0.14;
  const neckTopL = chin.x - neckHalfW * 0.80;
  const neckTopR = chin.x + neckHalfW * 0.80;
  const neckBaseL = neckBase.x - neckHalfW * 1.04;
  const neckBaseR = neckBase.x + neckHalfW * 1.04;
  const neckMidY = (neckTopY + neckBase.y) / 2;

  // Hand helper points
  const lHandMidY = lWri.y + handLen * 0.46;
  const lHandTipY = lWri.y + handLen;
  const lHandTipX = lWri.x - armWristR * 0.06;
  const lThumbX = lWriInnerX + palmHalfW * 0.52;
  const lThumbY = lWri.y + handLen * 0.40;

  const rHandMidY = rWri.y + handLen * 0.46;
  const rHandTipY = rWri.y + handLen;
  const rHandTipX = rWri.x + armWristR * 0.06;
  const rThumbX = rWriInnerX - palmHalfW * 0.52;
  const rThumbY = rWri.y + handLen * 0.40;

  // Exact C1-continuous waist & outer-hip crest anchors (silky hourglass/pear curve, ZERO sharp hip angle)
  const lHipCrestY = lWaist.y + (lHip.y - lWaist.y) * 0.92;
  const rHipCrestY = rWaist.y + (rHip.y - rWaist.y) * 0.92;
  const hipLeadIn = Math.min(34, (lHipCrestY - lWaist.y) * 0.44);
  const hipLeadOut = Math.min(46, (lKnee.y - lHipCrestY) * 0.24);
  const waistSpanH = Math.min(34, (lWaist.y - axillaY) * 0.34);

  // ── SINGLE UNIFIED CONTINUOUS ANATOMICAL BODY SILHOUETTE ───────────────────
  // Enforces exact C1 tangent continuity at neck, deltoid, waist, hip crest, and crotch arch!
  const bodySilhouettePath = [
    // Upper-left neck -> concave neck curve -> smooth trapezius slope -> rounded left deltoid cap
    `M ${round1(neckTopL)} ${round1(neckTopY)}`,
    `C ${round1(neckTopL + 2)} ${round1(neckMidY)} ${round1(neckBaseL + 4)} ${round1(neckBase.y - 6)} ${round1(neckBaseL)} ${round1(neckBase.y + 4)}`,
    `C ${round1(neckBaseL - shoulderSpan * 0.14)} ${round1(neckBase.y + trapDrop * 0.56)} ${round1(lAcromionX + armUpperR * 0.95)} ${round1(lSh.y - 8)} ${round1(lAcromionX)} ${round1(lSh.y - 1)}`,
    // Generous circular deltoid arc rolling seamlessly into vertical outer bicep (ZERO shoulder corner!)
    `C ${round1(lDeltoidOuterX - 1)} ${round1(lSh.y + armUpperR * 0.28)} ${round1(lDeltoidOuterX)} ${round1(lDeltoidOuterY - armUpperR * 0.62)} ${round1(lDeltoidOuterX)} ${round1(lDeltoidOuterY)}`,
    // Left outer arm: bicep -> elbow -> tapered forearm -> wrist
    `C ${round1(lDeltoidOuterX)} ${round1(lDeltoidOuterY + (lElb.y - lDeltoidOuterY) * 0.48)} ${round1(lElbOuterX - 2)} ${round1(lElb.y - 28)} ${round1(lElbOuterX)} ${round1(lElb.y)}`,
    `C ${round1(lElbOuterX - 3)} ${round1(lElb.y + (lWri.y - lElb.y) * 0.38)} ${round1(lWriOuterX - 2)} ${round1(lWri.y - 18)} ${round1(lWriOuterX)} ${round1(lWri.y)}`,
    // Left sculpted atelier hand
    `C ${round1(lWriOuterX - palmHalfW * 0.24)} ${round1(lHandMidY)} ${round1(lHandTipX - palmHalfW * 0.68)} ${round1(lHandTipY - 3)} ${round1(lHandTipX)} ${round1(lHandTipY)}`,
    `C ${round1(lHandTipX + palmHalfW * 0.58)} ${round1(lHandTipY)} ${round1(lWriInnerX + palmHalfW * 0.24)} ${round1(lWri.y + handLen * 0.72)} ${round1(lWriInnerX + 2)} ${round1(lWri.y + handLen * 0.52)}`,
    `C ${round1(lThumbX)} ${round1(lThumbY + 6)} ${round1(lThumbX)} ${round1(lThumbY - 11)} ${round1(lWriInnerX)} ${round1(lWri.y + handLen * 0.10)}`,
    `L ${round1(lWriInnerX)} ${round1(lWri.y)}`,
    // Left inner arm -> inner elbow -> crisp anatomical axilla (armpit fold, ZERO batwing webbing!)
    `C ${round1(lWriInnerX + 2)} ${round1(lWri.y - 22)} ${round1(lElbInnerX)} ${round1(lElb.y + 24)} ${round1(lElbInnerX)} ${round1(lElb.y)}`,
    `C ${round1(lElbInnerX + 2)} ${round1(lElb.y - 38)} ${round1(lAxillaX - 7)} ${round1(axillaY + 18)} ${round1(lAxillaX)} ${round1(axillaY)}`,
    // Left ribcage -> C1-smooth waist hollow -> C1-smooth outer hip crest -> outer thigh -> knee
    `C ${round1(lAxillaX + 1)} ${round1(axillaY + (lWaist.y - axillaY) * 0.45)} ${round1(lWaist.x)} ${round1(lWaist.y - waistSpanH)} ${round1(lWaist.x)} ${round1(lWaist.y)}`,
    `C ${round1(lWaist.x)} ${round1(lWaist.y + waistSpanH * 0.85)} ${round1(lHip.x)} ${round1(lHipCrestY - hipLeadIn)} ${round1(lHip.x)} ${round1(lHipCrestY)}`,
    `C ${round1(lHip.x)} ${round1(lHipCrestY + hipLeadOut)} ${round1(lKneeOuterX - 4)} ${round1(lKnee.y - 54)} ${round1(lKneeOuterX)} ${round1(lKnee.y)}`,
    // Left outer calf -> slender ankle -> rounded front-facing foot
    `C ${round1(lCalfOuterX)} ${round1(lCalfY)} ${round1(lAnkOuterX - 3)} ${round1(lAnk.y - 34)} ${round1(lAnkOuterX)} ${round1(lAnk.y)}`,
    `C ${round1(lFootOuterX)} ${round1(lAnk.y + (lFoot.y - lAnk.y) * 0.60)} ${round1(lFootOuterX)} ${round1(lFoot.y)} ${round1(lFootMidX)} ${round1(lFoot.y)}`,
    `C ${round1(lFootInnerX)} ${round1(lFoot.y)} ${round1(lFootInnerX)} ${round1(lAnk.y + (lFoot.y - lAnk.y) * 0.62)} ${round1(lAnkInnerX)} ${round1(lAnk.y)}`,
    // Left inner ankle -> inner calf -> inner knee -> smooth inner thigh up into rounded crotch arch
    `C ${round1(lAnkInnerX + 2)} ${round1(lAnk.y - 32)} ${round1(lCalfInnerX)} ${round1(lCalfY + 10)} ${round1(lKneeInnerX)} ${round1(lKnee.y)}`,
    `C ${round1(lKneeInnerX + 3)} ${round1(lKnee.y - 52)} ${round1(pelvis.x - crotchHalfArch - 6)} ${round1(crotchY + 44)} ${round1(pelvis.x - crotchHalfArch)} ${round1(crotchY + 4)}`,
    `Q ${round1(pelvis.x)} ${round1(crotchY - 5)} ${round1(pelvis.x + crotchHalfArch)} ${round1(crotchY + 4)}`,
    // Right inner thigh -> inner knee -> inner calf -> inner ankle -> rounded front-facing foot
    `C ${round1(pelvis.x + crotchHalfArch + 6)} ${round1(crotchY + 44)} ${round1(rKneeInnerX - 3)} ${round1(rKnee.y - 52)} ${round1(rKneeInnerX)} ${round1(rKnee.y)}`,
    `C ${round1(rCalfInnerX)} ${round1(rCalfY + 10)} ${round1(rAnkInnerX - 2)} ${round1(rAnk.y - 32)} ${round1(rAnkInnerX)} ${round1(rAnk.y)}`,
    `C ${round1(rFootInnerX)} ${round1(rAnk.y + (rFoot.y - rAnk.y) * 0.62)} ${round1(rFootInnerX)} ${round1(rFoot.y)} ${round1(rFootMidX)} ${round1(rFoot.y)}`,
    `C ${round1(rFootOuterX)} ${round1(rFoot.y)} ${round1(rFootOuterX)} ${round1(rAnk.y + (rFoot.y - rAnk.y) * 0.60)} ${round1(rAnkOuterX)} ${round1(rAnk.y)}`,
    // Right outer calf -> knee -> thigh -> C1-smooth hip crest -> C1-smooth waist -> ribcage -> axilla
    `C ${round1(rAnkOuterX + 3)} ${round1(rAnk.y - 34)} ${round1(rCalfOuterX)} ${round1(rCalfY)} ${round1(rKneeOuterX)} ${round1(rKnee.y)}`,
    `C ${round1(rKneeOuterX + 4)} ${round1(rKnee.y - 54)} ${round1(rHip.x)} ${round1(rHipCrestY + hipLeadOut)} ${round1(rHip.x)} ${round1(rHipCrestY)}`,
    `C ${round1(rHip.x)} ${round1(rHipCrestY - hipLeadIn)} ${round1(rWaist.x)} ${round1(rWaist.y + waistSpanH * 0.85)} ${round1(rWaist.x)} ${round1(rWaist.y)}`,
    `C ${round1(rWaist.x)} ${round1(rWaist.y - waistSpanH)} ${round1(rAxillaX - 1)} ${round1(axillaY + (rWaist.y - axillaY) * 0.45)} ${round1(rAxillaX)} ${round1(axillaY)}`,
    // Right inner arm down to sculpted atelier hand
    `C ${round1(rAxillaX + 7)} ${round1(axillaY + 18)} ${round1(rElbInnerX - 2)} ${round1(rElb.y - 38)} ${round1(rElbInnerX)} ${round1(rElb.y)}`,
    `C ${round1(rElbInnerX)} ${round1(rElb.y + 24)} ${round1(rWriInnerX - 2)} ${round1(rWri.y - 22)} ${round1(rWriInnerX)} ${round1(rWri.y)}`,
    `L ${round1(rWriInnerX)} ${round1(rWri.y + handLen * 0.10)}`,
    `C ${round1(rThumbX)} ${round1(rThumbY - 11)} ${round1(rThumbX)} ${round1(rThumbY + 6)} ${round1(rWriInnerX - 2)} ${round1(rWri.y + handLen * 0.52)}`,
    `C ${round1(rWriInnerX - palmHalfW * 0.24)} ${round1(rWri.y + handLen * 0.72)} ${round1(rHandTipX - palmHalfW * 0.58)} ${round1(rHandTipY)} ${round1(rHandTipX)} ${round1(rHandTipY)}`,
    `C ${round1(rHandTipX + palmHalfW * 0.68)} ${round1(rHandTipY - 3)} ${round1(rWriOuterX + palmHalfW * 0.24)} ${round1(rHandMidY)} ${round1(rWriOuterX)} ${round1(rWri.y)}`,
    // Right outer forearm -> elbow -> bicep -> C1-rounded deltoid cap -> graceful trapezius -> concave neck
    `C ${round1(rWriOuterX + 2)} ${round1(rWri.y - 18)} ${round1(rElbOuterX + 3)} ${round1(rElb.y + (rWri.y - rElb.y) * 0.38)} ${round1(rElbOuterX)} ${round1(rElb.y)}`,
    `C ${round1(rElbOuterX + 2)} ${round1(rElb.y - 28)} ${round1(rDeltoidOuterX)} ${round1(rDeltoidOuterY + (rElb.y - rDeltoidOuterY) * 0.48)} ${round1(rDeltoidOuterX)} ${round1(rDeltoidOuterY)}`,
    `C ${round1(rDeltoidOuterX)} ${round1(rDeltoidOuterY - armUpperR * 0.62)} ${round1(rDeltoidOuterX + 1)} ${round1(rSh.y + armUpperR * 0.28)} ${round1(rAcromionX)} ${round1(rSh.y - 1)}`,
    `C ${round1(rAcromionX - armUpperR * 0.95)} ${round1(rSh.y - 8)} ${round1(neckBaseR + shoulderSpan * 0.14)} ${round1(neckBase.y + trapDrop * 0.56)} ${round1(neckBaseR)} ${round1(neckBase.y + 4)}`,
    `C ${round1(neckBaseR - 4)} ${round1(neckBase.y - 6)} ${round1(neckTopR - 2)} ${round1(neckMidY)} ${round1(neckTopR)} ${round1(neckTopY)}`,
    `Z`,
  ].join(' ');

  // Soft regional volumetric shading paths (all continuous cubic-Beziers, zero seam lines, zero flat crotch shelf)
  const torsoPath = [
    `M ${round1(neckBaseL)} ${round1(neckBase.y + 4)}`,
    `C ${round1(neckBaseL - shoulderSpan * 0.14)} ${round1(neckBase.y + trapDrop * 0.56)} ${round1(lAcromionX + armUpperR * 0.85)} ${round1(lSh.y - 6)} ${round1(lAcromionX)} ${round1(lSh.y - 1)}`,
    `C ${round1(lSh.x - 2)} ${round1(lSh.y + 24)} ${round1(lAxillaX)} ${round1(axillaY - 14)} ${round1(lAxillaX)} ${round1(axillaY)}`,
    `C ${round1(lAxillaX + 1)} ${round1(axillaY + (lWaist.y - axillaY) * 0.45)} ${round1(lWaist.x)} ${round1(lWaist.y - waistSpanH)} ${round1(lWaist.x)} ${round1(lWaist.y)}`,
    `C ${round1(lWaist.x)} ${round1(lWaist.y + waistSpanH * 0.85)} ${round1(lHip.x)} ${round1(lHipCrestY - hipLeadIn)} ${round1(lHip.x)} ${round1(lHipCrestY)}`,
    `C ${round1(lHip.x + hipSpan * 0.16)} ${round1(pelvis.y + 22)} ${round1(pelvis.x - hipSpan * 0.18)} ${round1(crotchY + 2)} ${round1(pelvis.x)} ${round1(crotchY)}`,
    `C ${round1(pelvis.x + hipSpan * 0.18)} ${round1(crotchY + 2)} ${round1(rHip.x - hipSpan * 0.16)} ${round1(pelvis.y + 22)} ${round1(rHip.x)} ${round1(rHipCrestY)}`,
    `C ${round1(rHip.x)} ${round1(rHipCrestY - hipLeadIn)} ${round1(rWaist.x)} ${round1(rWaist.y + waistSpanH * 0.85)} ${round1(rWaist.x)} ${round1(rWaist.y)}`,
    `C ${round1(rWaist.x)} ${round1(rWaist.y - waistSpanH)} ${round1(rAxillaX - 1)} ${round1(axillaY + (rWaist.y - axillaY) * 0.45)} ${round1(rAxillaX)} ${round1(axillaY)}`,
    `C ${round1(rAxillaX)} ${round1(axillaY - 14)} ${round1(rSh.x + 2)} ${round1(rSh.y + 24)} ${round1(rAcromionX)} ${round1(rSh.y - 1)}`,
    `C ${round1(rAcromionX - armUpperR * 0.85)} ${round1(rSh.y - 6)} ${round1(neckBaseR + shoulderSpan * 0.14)} ${round1(neckBase.y + trapDrop * 0.56)} ${round1(neckBaseR)} ${round1(neckBase.y + 4)}`,
    `Z`,
  ].join(' ');

  const leftArmPath = [
    `M ${round1(lAcromionX)} ${round1(lSh.y - 1)}`,
    `C ${round1(lDeltoidOuterX - 1)} ${round1(lSh.y + armUpperR * 0.28)} ${round1(lDeltoidOuterX)} ${round1(lDeltoidOuterY - armUpperR * 0.62)} ${round1(lDeltoidOuterX)} ${round1(lDeltoidOuterY)}`,
    `C ${round1(lDeltoidOuterX)} ${round1(lDeltoidOuterY + (lElb.y - lDeltoidOuterY) * 0.48)} ${round1(lElbOuterX - 2)} ${round1(lElb.y - 28)} ${round1(lElbOuterX)} ${round1(lElb.y)}`,
    `C ${round1(lElbOuterX - 3)} ${round1(lElb.y + (lWri.y - lElb.y) * 0.38)} ${round1(lWriOuterX - 2)} ${round1(lWri.y - 18)} ${round1(lWriOuterX)} ${round1(lWri.y)}`,
    `C ${round1(lWriOuterX - palmHalfW * 0.24)} ${round1(lHandMidY)} ${round1(lHandTipX - palmHalfW * 0.68)} ${round1(lHandTipY - 3)} ${round1(lHandTipX)} ${round1(lHandTipY)}`,
    `C ${round1(lHandTipX + palmHalfW * 0.58)} ${round1(lHandTipY)} ${round1(lWriInnerX + 2)} ${round1(lWri.y + handLen * 0.60)} ${round1(lWriInnerX)} ${round1(lWri.y)}`,
    `C ${round1(lWriInnerX + 2)} ${round1(lWri.y - 22)} ${round1(lElbInnerX)} ${round1(lElb.y + 24)} ${round1(lElbInnerX)} ${round1(lElb.y)}`,
    `C ${round1(lElbInnerX + 2)} ${round1(lElb.y - 38)} ${round1(lAxillaX - 7)} ${round1(axillaY + 18)} ${round1(lAxillaX)} ${round1(axillaY)}`,
    `C ${round1(lSh.x + 6)} ${round1(lSh.y + 18)} ${round1(lAcromionX + 4)} ${round1(lSh.y + 4)} ${round1(lAcromionX)} ${round1(lSh.y - 1)}`,
    `Z`,
  ].join(' ');

  const rightArmPath = [
    `M ${round1(rAcromionX)} ${round1(rSh.y - 1)}`,
    `C ${round1(rDeltoidOuterX + 1)} ${round1(rSh.y + armUpperR * 0.28)} ${round1(rDeltoidOuterX)} ${round1(rDeltoidOuterY - armUpperR * 0.62)} ${round1(rDeltoidOuterX)} ${round1(rDeltoidOuterY)}`,
    `C ${round1(rDeltoidOuterX)} ${round1(rDeltoidOuterY + (rElb.y - rDeltoidOuterY) * 0.48)} ${round1(rElbOuterX + 2)} ${round1(rElb.y - 28)} ${round1(rElbOuterX)} ${round1(rElb.y)}`,
    `C ${round1(rElbOuterX + 3)} ${round1(rElb.y + (rWri.y - rElb.y) * 0.38)} ${round1(rWriOuterX + 2)} ${round1(rWri.y - 18)} ${round1(rWriOuterX)} ${round1(rWri.y)}`,
    `C ${round1(rWriOuterX + palmHalfW * 0.24)} ${round1(rHandMidY)} ${round1(rHandTipX + palmHalfW * 0.68)} ${round1(rHandTipY - 3)} ${round1(rHandTipX)} ${round1(rHandTipY)}`,
    `C ${round1(rHandTipX - palmHalfW * 0.58)} ${round1(rHandTipY)} ${round1(rWriInnerX - 2)} ${round1(rWri.y + handLen * 0.60)} ${round1(rWriInnerX)} ${round1(rWri.y)}`,
    `C ${round1(rWriInnerX - 2)} ${round1(rWri.y - 22)} ${round1(rElbInnerX)} ${round1(rElb.y + 24)} ${round1(rElbInnerX)} ${round1(rElb.y)}`,
    `C ${round1(rElbInnerX - 2)} ${round1(rElb.y - 38)} ${round1(rAxillaX + 7)} ${round1(axillaY + 18)} ${round1(rAxillaX)} ${round1(axillaY)}`,
    `C ${round1(rSh.x - 6)} ${round1(rSh.y + 18)} ${round1(rAcromionX - 4)} ${round1(rSh.y + 4)} ${round1(rAcromionX)} ${round1(rSh.y - 1)}`,
    `Z`,
  ].join(' ');

  const leftLegPath = [
    `M ${round1(lHip.x)} ${round1(lHipCrestY)}`,
    `C ${round1(lHip.x)} ${round1(lHipCrestY + hipLeadOut)} ${round1(lKneeOuterX - 4)} ${round1(lKnee.y - 54)} ${round1(lKneeOuterX)} ${round1(lKnee.y)}`,
    `C ${round1(lCalfOuterX)} ${round1(lCalfY)} ${round1(lAnkOuterX - 3)} ${round1(lAnk.y - 34)} ${round1(lAnkOuterX)} ${round1(lAnk.y)}`,
    `C ${round1(lFootOuterX)} ${round1(lAnk.y + (lFoot.y - lAnk.y) * 0.60)} ${round1(lFootOuterX)} ${round1(lFoot.y)} ${round1(lFootMidX)} ${round1(lFoot.y)}`,
    `C ${round1(lFootInnerX)} ${round1(lFoot.y)} ${round1(lFootInnerX)} ${round1(lAnk.y + (lFoot.y - lAnk.y) * 0.62)} ${round1(lAnkInnerX)} ${round1(lAnk.y)}`,
    `C ${round1(lAnkInnerX + 2)} ${round1(lAnk.y - 32)} ${round1(lCalfInnerX)} ${round1(lCalfY + 10)} ${round1(lKneeInnerX)} ${round1(lKnee.y)}`,
    `C ${round1(lKneeInnerX + 3)} ${round1(lKnee.y - 52)} ${round1(pelvis.x - crotchHalfArch - 6)} ${round1(crotchY + 44)} ${round1(pelvis.x - crotchHalfArch)} ${round1(crotchY + 4)}`,
    `C ${round1(lHip.x + hipSpan * 0.22)} ${round1(pelvis.y + 8)} ${round1(lHip.x + 6)} ${round1(lHipCrestY + 6)} ${round1(lHip.x)} ${round1(lHipCrestY)}`,
    `Z`,
  ].join(' ');

  const rightLegPath = [
    `M ${round1(rHip.x)} ${round1(rHipCrestY)}`,
    `C ${round1(rHip.x)} ${round1(rHipCrestY + hipLeadOut)} ${round1(rKneeOuterX + 4)} ${round1(rKnee.y - 54)} ${round1(rKneeOuterX)} ${round1(rKnee.y)}`,
    `C ${round1(rCalfOuterX)} ${round1(rCalfY)} ${round1(rAnkOuterX + 3)} ${round1(rAnk.y - 34)} ${round1(rAnkOuterX)} ${round1(rAnk.y)}`,
    `C ${round1(rFootOuterX)} ${round1(rAnk.y + (rFoot.y - rAnk.y) * 0.60)} ${round1(rFootOuterX)} ${round1(rFoot.y)} ${round1(rFootMidX)} ${round1(rFoot.y)}`,
    `C ${round1(rFootInnerX)} ${round1(rFoot.y)} ${round1(rFootInnerX)} ${round1(rAnk.y + (rFoot.y - rAnk.y) * 0.62)} ${round1(rAnkInnerX)} ${round1(rAnk.y)}`,
    `C ${round1(rAnkInnerX - 2)} ${round1(rAnk.y - 32)} ${round1(rCalfInnerX)} ${round1(rCalfY + 10)} ${round1(rKneeInnerX)} ${round1(rKnee.y)}`,
    `C ${round1(rKneeInnerX - 3)} ${round1(rKnee.y - 52)} ${round1(pelvis.x + crotchHalfArch + 6)} ${round1(crotchY + 44)} ${round1(pelvis.x + crotchHalfArch)} ${round1(crotchY + 4)}`,
    `C ${round1(rHip.x - hipSpan * 0.22)} ${round1(pelvis.y + 8)} ${round1(rHip.x - 6)} ${round1(rHipCrestY + 6)} ${round1(rHip.x)} ${round1(rHipCrestY)}`,
    `Z`,
  ].join(' ');

  const headPath = [
    `M ${round1(crown.x)} ${round1(crown.y)}`,
    `C ${round1(crown.x + headRx * 0.98)} ${round1(crown.y)} ${round1(crown.x + headRx * 1.07)} ${round1(headCy - headH * 0.06)} ${round1(crown.x + headRx * 0.96)} ${round1(headCy + headH * 0.16)}`,
    `C ${round1(crown.x + headRx * 0.84)} ${round1(chin.y - headH * 0.16)} ${round1(chin.x + headRx * 0.44)} ${round1(chin.y - 3)} ${round1(chin.x)} ${round1(chin.y)}`,
    `C ${round1(chin.x - headRx * 0.44)} ${round1(chin.y - 3)} ${round1(crown.x - headRx * 0.84)} ${round1(chin.y - headH * 0.16)} ${round1(crown.x - headRx * 0.96)} ${round1(headCy + headH * 0.16)}`,
    `C ${round1(crown.x - headRx * 1.07)} ${round1(headCy - headH * 0.06)} ${round1(crown.x - headRx * 0.98)} ${round1(crown.y)} ${round1(crown.x)} ${round1(crown.y)}`,
    `Z`,
  ].join(' ');

  const neckPath = [
    `M ${round1(neckTopL)} ${round1(neckTopY)}`,
    `L ${round1(neckTopR)} ${round1(neckTopY)}`,
    `Q ${round1(neckBase.x + neckHalfW * 0.84)} ${round1(neckMidY)} ${round1(neckBaseR)} ${round1(neckBase.y + 12)}`,
    `Q ${round1(neckBase.x)} ${round1(neckBase.y + 18)} ${round1(neckBaseL)} ${round1(neckBase.y + 12)}`,
    `Q ${round1(neckBase.x - neckHalfW * 0.84)} ${round1(neckMidY)} ${round1(neckTopL)} ${round1(neckTopY)}`,
    `Z`,
  ].join(' ');

  // Delicate, subtle atelier form hints (never flat cartoon lines)
  const clavY = neckBase.y + trapDrop * 0.62;
  const clavSpan = Math.min(shoulderSpan * 0.34, chestHalfW * 0.82);
  const claviclePath = `M ${round1(neckBase.x - clavSpan)} ${round1(clavY - 3)} Q ${round1(neckBase.x - clavSpan * 0.45)} ${round1(clavY + 6)} ${round1(neckBase.x - 8)} ${round1(clavY + 10)} M ${round1(neckBase.x + 8)} ${round1(clavY + 10)} Q ${round1(neckBase.x + clavSpan * 0.45)} ${round1(clavY + 6)} ${round1(neckBase.x + clavSpan)} ${round1(clavY - 3)}`;
  const centerLinePath = `M ${round1(neckBase.x)} ${round1(clavY + 14)} Q ${round1(chestC.x)} ${round1((chestC.y + lWaist.y) / 2)} ${round1(pelvis.x)} ${round1(lWaist.y + 18)}`;
  const chestContourY = chestC.y + (isFemale ? 18 : 12);
  const chestArcSpan = chestHalfW * 0.66;
  const chestContourPath = isFemale
    ? `M ${round1(chestC.x - chestArcSpan)} ${round1(chestContourY - 3)} Q ${round1(chestC.x - chestArcSpan * 0.48)} ${round1(chestContourY + 11)} ${round1(chestC.x - 6)} ${round1(chestContourY - 1)} M ${round1(chestC.x + 6)} ${round1(chestContourY - 1)} Q ${round1(chestC.x + chestArcSpan * 0.48)} ${round1(chestContourY + 11)} ${round1(chestC.x + chestArcSpan)} ${round1(chestContourY - 3)}`
    : isMale
      ? `M ${round1(chestC.x - chestArcSpan)} ${round1(chestContourY)} Q ${round1(chestC.x - chestArcSpan * 0.48)} ${round1(chestContourY + 6)} ${round1(chestC.x - 8)} ${round1(chestContourY)} M ${round1(chestC.x + 8)} ${round1(chestContourY)} Q ${round1(chestC.x + chestArcSpan * 0.48)} ${round1(chestContourY + 6)} ${round1(chestC.x + chestArcSpan)} ${round1(chestContourY)}`
      : '';

  const waistHollowPath = `M ${round1(lWaist.x + waistSpan * 0.16)} ${round1(lWaist.y + 2)} Q ${round1(pelvis.x)} ${round1(lWaist.y + 8)} ${round1(rWaist.x - waistSpan * 0.16)} ${round1(rWaist.y + 2)}`;
  const chinShadowPath = `M ${round1(chin.x - neckHalfW * 0.76)} ${round1(chin.y - 4)} Q ${round1(chin.x)} ${round1(chin.y + 16)} ${round1(chin.x + neckHalfW * 0.76)} ${round1(chin.y - 4)} Q ${round1(chin.x)} ${round1(chin.y + 4)} ${round1(chin.x - neckHalfW * 0.76)} ${round1(chin.y - 4)} Z`;
  const pelvisContourPath = `M ${round1(lHip.x + hipSpan * 0.14)} ${round1(lHipCrestY + 12)} Q ${round1(pelvis.x)} ${round1(crotchY + 4)} ${round1(rHip.x - hipSpan * 0.14)} ${round1(rHipCrestY + 12)}`;

  return {
    skinBase,
    skinShadow,
    skinDeepShadow,
    skinHighlight,
    skinRim,
    shoulderSpan,
    headH,
    headCy,
    headRx,
    crown,
    chin,
    chestC,
    footFloorY: Math.max(lFoot.y, rFoot.y) + 5,
    leftFootX: lFootMidX,
    rightFootX: rFootMidX,
    ankleHalfW,
    bodySilhouettePath,
    torsoPath,
    leftArmPath,
    rightArmPath,
    leftLegPath,
    rightLegPath,
    headPath,
    neckPath,
    claviclePath,
    centerLinePath,
    chestContourPath,
    waistHollowPath,
    chinShadowPath,
    pelvisContourPath,
    landmarkPoints: [
      crown,
      neckBase,
      lSh,
      rSh,
      chestC,
      lWaist,
      rWaist,
      lHip,
      rHip,
      pelvis,
      lKnee,
      rKnee,
      lAnk,
      rAnk,
    ],
  };
}

export const MannequinCanvas: React.FC<MannequinCanvasProps> = ({
  mannequinSpec,
  garments = [],
  compositeUri,
  showComposite = true,
  width = DEFAULT_WIDTH,
  height = DEFAULT_HEIGHT,
  style,
  testID = 'mannequin-canvas',
  showLandmarks = false,
  emptyLabel = 'Select garments to try on',
}) => {
  const [compositeError, setCompositeError] = useState(false);
  const [compositeLoaded, setCompositeLoaded] = useState(false);
  const compositeOpacity = useRef(new Animated.Value(0)).current;

  const normalizedCompositeUri =
    typeof compositeUri === 'string' && compositeUri.trim().length > 0 ? compositeUri.trim() : null;

  useEffect(() => {
    setCompositeError(false);
    setCompositeLoaded(false);
    compositeOpacity.setValue(0);
  }, [normalizedCompositeUri, compositeOpacity]);

  useEffect(() => {
    if (!showComposite) {
      compositeOpacity.setValue(0);
    } else if (compositeLoaded) {
      compositeOpacity.setValue(1);
    }
  }, [showComposite, compositeLoaded, compositeOpacity]);

  const handleCompositeLoad = () => {
    setCompositeLoaded(true);
    Animated.timing(compositeOpacity, {
      toValue: 1,
      duration: 180,
      useNativeDriver: true,
    }).start();
  };

  const activeSpec = useMemo(
    () => mannequinSpec ?? buildOfflineFallbackMannequinSpec(),
    [mannequinSpec],
  );

  // Use canonical 768x1024 viewBox space so SVG paths stay crisp at any screen dimension
  const vbW = activeSpec.canvasWidth || 768;
  const vbH = activeSpec.canvasHeight || 1024;

  const anatomy = useMemo(() => buildMannequinAnatomy(activeSpec, vbW, vbH), [activeSpec, vbW, vbH]);

  const layers = useMemo(
    () => computeCanvasGarmentLayers(garments, activeSpec, width, height),
    [garments, activeSpec, width, height],
  );

  const shouldRenderComposite = Boolean(normalizedCompositeUri && showComposite && !compositeError);
  const showInteractiveSvg = !shouldRenderComposite || !compositeLoaded;
  const gradSuffix = useMemo(() => activeSpec.id.replace(/[^a-zA-Z0-9_-]/g, ''), [activeSpec.id]);

  return (
    <View
      testID={testID}
      style={[styles.container, { width, height }, style]}
      accessibilityLabel={`Mannequin preview (${activeSpec.bodyType})`}
    >
      {showInteractiveSvg ? (
        <>
          <Svg
            testID={`${testID}-svg`}
            width={width}
            height={height}
            viewBox={`0 0 ${vbW} ${vbH}`}
            style={StyleSheet.absoluteFill}
          >
            <Defs>
              <LinearGradient id={`studioBg-${gradSuffix}`} x1="0" y1="0" x2="0" y2="1">
                <Stop offset="0%" stopColor="#FAF8F5" />
                <Stop offset="66%" stopColor="#F1EEE8" />
                <Stop offset="100%" stopColor="#E5E0D7" />
              </LinearGradient>
              <RadialGradient id={`studioKey-${gradSuffix}`} cx="48%" cy="32%" r="54%">
                <Stop offset="0%" stopColor="#FFFFFF" stopOpacity="0.62" />
                <Stop offset="55%" stopColor="#FAF8F4" stopOpacity="0.22" />
                <Stop offset="100%" stopColor="#ECE9E2" stopOpacity="0" />
              </RadialGradient>
              <LinearGradient id={`skinBody-${gradSuffix}`} x1="0.06" y1="0.08" x2="0.96" y2="0.14">
                <Stop offset="0%" stopColor={anatomy.skinShadow} />
                <Stop offset="20%" stopColor={anatomy.skinHighlight} />
                <Stop offset="44%" stopColor={anatomy.skinBase} />
                <Stop offset="76%" stopColor={anatomy.skinBase} />
                <Stop offset="94%" stopColor={anatomy.skinShadow} />
                <Stop offset="100%" stopColor={anatomy.skinDeepShadow} />
              </LinearGradient>
              <LinearGradient id={`bodyVerticalShade-${gradSuffix}`} x1="0" y1="0" x2="0" y2="1">
                <Stop offset="0%" stopColor={anatomy.skinRim} stopOpacity="0.14" />
                <Stop offset="48%" stopColor={anatomy.skinBase} stopOpacity="0" />
                <Stop offset="100%" stopColor={anatomy.skinDeepShadow} stopOpacity="0.16" />
              </LinearGradient>
              <RadialGradient id={`headGrad-${gradSuffix}`} cx="38%" cy="32%" r="64%">
                <Stop offset="0%" stopColor={anatomy.skinRim} />
                <Stop offset="32%" stopColor={anatomy.skinHighlight} />
                <Stop offset="68%" stopColor={anatomy.skinBase} />
                <Stop offset="100%" stopColor={anatomy.skinShadow} />
              </RadialGradient>
              <LinearGradient id={`limbOverlay-${gradSuffix}`} x1="0" y1="0" x2="1" y2="0">
                <Stop offset="0%" stopColor={anatomy.skinShadow} stopOpacity="0.14" />
                <Stop offset="35%" stopColor={anatomy.skinHighlight} stopOpacity="0.16" />
                <Stop offset="70%" stopColor={anatomy.skinBase} stopOpacity="0" />
                <Stop offset="100%" stopColor={anatomy.skinDeepShadow} stopOpacity="0.14" />
              </LinearGradient>
              <RadialGradient id={`torsoCoreLight-${gradSuffix}`} cx="44%" cy="32%" r="54%">
                <Stop offset="0%" stopColor={anatomy.skinRim} stopOpacity="0.24" />
                <Stop offset="58%" stopColor={anatomy.skinHighlight} stopOpacity="0.06" />
                <Stop offset="100%" stopColor={anatomy.skinBase} stopOpacity="0" />
              </RadialGradient>
              <RadialGradient id={`floorShadow-${gradSuffix}`} cx="50%" cy="50%" r="50%">
                <Stop offset="0%" stopColor="#1E1B18" stopOpacity="0.24" />
                <Stop offset="58%" stopColor="#1E1B18" stopOpacity="0.10" />
                <Stop offset="100%" stopColor="#1E1B18" stopOpacity="0" />
              </RadialGradient>
            </Defs>

            <Rect width={vbW} height={vbH} fill={`url(#studioBg-${gradSuffix})`} />
            <Rect width={vbW} height={vbH} fill={`url(#studioKey-${gradSuffix})`} />
            <Ellipse
              cx={round1(vbW * 0.5)}
              cy={round1(anatomy.footFloorY)}
              rx={round1(Math.max(96, anatomy.shoulderSpan * 0.68))}
              ry={18}
              fill={`url(#floorShadow-${gradSuffix})`}
            />
            <Ellipse
              cx={round1(anatomy.leftFootX)}
              cy={round1(anatomy.footFloorY - 2)}
              rx={round1(Math.max(22, anatomy.ankleHalfW * 1.45))}
              ry={6.5}
              fill="#1E1B18"
              fillOpacity={0.14}
            />
            <Ellipse
              cx={round1(anatomy.rightFootX)}
              cy={round1(anatomy.footFloorY - 2)}
              rx={round1(Math.max(22, anatomy.ankleHalfW * 1.45))}
              ry={6.5}
              fill="#1E1B18"
              fillOpacity={0.14}
            />

            {/* Single unified continuous sculpted mannequin silhouette (zero shoulder/neck/crotch seams) */}
            <G stroke="none">
              <Path
                testID={`${testID}-body`}
                d={anatomy.bodySilhouettePath}
                fill={`url(#skinBody-${gradSuffix})`}
                stroke={anatomy.skinDeepShadow}
                strokeOpacity={0.24}
                strokeWidth={1.1}
                strokeLinejoin="round"
              />
              <Path d={anatomy.bodySilhouettePath} fill={`url(#bodyVerticalShade-${gradSuffix})`} />
              {/* Subtle translucent regional volumetric overlays (seamless, never opaque cut-outs) */}
              <Path testID={`${testID}-left-leg`} d={anatomy.leftLegPath} fill={`url(#limbOverlay-${gradSuffix})`} />
              <Path testID={`${testID}-right-leg`} d={anatomy.rightLegPath} fill={`url(#limbOverlay-${gradSuffix})`} />
              <Path testID={`${testID}-left-arm`} d={anatomy.leftArmPath} fill={`url(#limbOverlay-${gradSuffix})`} />
              <Path testID={`${testID}-right-arm`} d={anatomy.rightArmPath} fill={`url(#limbOverlay-${gradSuffix})`} />
              <Path testID={`${testID}-neck`} d={anatomy.neckPath} fill={`url(#limbOverlay-${gradSuffix})`} fillOpacity={0.28} />
              <Path testID={`${testID}-torso`} d={anatomy.torsoPath} fill={`url(#torsoCoreLight-${gradSuffix})`} />
              <Path d={anatomy.chinShadowPath} fill={anatomy.skinDeepShadow} fillOpacity={0.28} />
              <Path
                testID={`${testID}-head`}
                d={anatomy.headPath}
                fill={`url(#headGrad-${gradSuffix})`}
                stroke={anatomy.skinShadow}
                strokeOpacity={0.24}
                strokeWidth={1.0}
              />
            </G>

            {/* Delicate atelier anatomical shading contours */}
            <Path
              d={anatomy.claviclePath}
              fill="none"
              stroke={anatomy.skinDeepShadow}
              strokeOpacity={0.18}
              strokeWidth={1.6}
              strokeLinecap="round"
            />
            {anatomy.chestContourPath ? (
              <Path
                d={anatomy.chestContourPath}
                fill="none"
                stroke={anatomy.skinDeepShadow}
                strokeOpacity={0.12}
                strokeWidth={1.4}
                strokeLinecap="round"
              />
            ) : null}
            <Path
              d={anatomy.centerLinePath}
              fill="none"
              stroke={anatomy.skinDeepShadow}
              strokeOpacity={0.08}
              strokeWidth={1.1}
              strokeLinecap="round"
            />
            <Path
              d={anatomy.waistHollowPath}
              fill="none"
              stroke={anatomy.skinDeepShadow}
              strokeOpacity={0.07}
              strokeWidth={1.0}
              strokeLinecap="round"
            />
            <Path
              d={anatomy.pelvisContourPath}
              fill="none"
              stroke={anatomy.skinDeepShadow}
              strokeOpacity={0.08}
              strokeWidth={1.1}
              strokeLinecap="round"
            />

            {showLandmarks && (
              <G testID={`${testID}-landmarks`}>
                {anatomy.landmarkPoints.map((p, idx) => (
                  <Circle
                    key={idx}
                    cx={round1(p.x)}
                    cy={round1(p.y)}
                    r={4}
                    fill="#1E6F50"
                    fillOpacity={0.65}
                  />
                ))}
              </G>
            )}
          </Svg>

          {layers.map((layer) => {
            const { garment } = layer;
            const hasImage = garment.imageUri !== undefined && garment.imageUri !== '';
            const imageSource =
              typeof garment.imageUri === 'number'
                ? garment.imageUri
                : typeof garment.imageUri === 'string' && garment.imageUri.length > 0
                  ? { uri: garment.imageUri }
                  : undefined;

            const outerHeight = layer.clipHeight ?? layer.height;

            return (
              <View
                key={`${garment.slot}-${garment.id}`}
                testID={`${testID}-layer-${garment.slot}-${garment.id}`}
                pointerEvents="none"
                style={{
                  position: 'absolute',
                  left: layer.left,
                  top: layer.top,
                  width: layer.width,
                  height: outerHeight,
                  zIndex: layer.zIndex,
                  overflow: layer.clipHeight ? 'hidden' : 'visible',
                  transform: layer.rotationDeg ? [{ rotate: `${layer.rotationDeg}deg` }] : undefined,
                }}
              >
                {hasImage && imageSource ? (
                  <MediaImage
                    testID={`${testID}-image-${garment.slot}-${garment.id}`}
                    source={imageSource}
                    style={{
                      width: layer.width,
                      height: layer.height,
                    }}
                    resizeMode="contain"
                  />
                ) : (
                  <View
                    style={[
                      styles.placeholderBlock,
                      {
                        backgroundColor:
                          garment.placeholderColor ?? SLOT_PLACEHOLDER_COLORS[garment.slot] ?? '#E0E0E0',
                      },
                    ]}
                  >
                    <Text style={styles.placeholderText}>{garment.name || garment.slot}</Text>
                  </View>
                )}
              </View>
            );
          })}

          {layers.length === 0 && emptyLabel ? (
            <View style={styles.emptyLabel} pointerEvents="none">
              <Text style={styles.emptyLabelText}>{emptyLabel}</Text>
            </View>
          ) : null}
        </>
      ) : null}

      {shouldRenderComposite ? (
        <Animated.View
          pointerEvents="none"
          style={[StyleSheet.absoluteFill, styles.compositeOverlay, { opacity: compositeOpacity }]}
        >
          <MediaImage
            testID={`${testID}-composite`}
            source={{ uri: normalizedCompositeUri as string }}
            style={styles.compositeImage}
            resizeMode="contain"
            fadeDuration={0}
            onLoad={handleCompositeLoad}
            onError={() => {
              setCompositeError(true);
              setCompositeLoaded(false);
            }}
          />
        </Animated.View>
      ) : null}
    </View>
  );
};

export default MannequinCanvas;

const styles = StyleSheet.create({
  container: {
    position: 'relative',
    overflow: 'hidden',
    backgroundColor: '#FAF8F5',
    borderRadius: 20,
  },
  compositeOverlay: {
    backgroundColor: '#F1EEE8',
    alignItems: 'center',
    justifyContent: 'center',
    zIndex: 20,
  },
  compositeImage: {
    width: '100%',
    height: '100%',
  },
  placeholderBlock: {
    width: '100%',
    height: '100%',
    borderRadius: 8,
    alignItems: 'center',
    justifyContent: 'center',
    opacity: 0.78,
    paddingHorizontal: 4,
  },
  placeholderText: {
    fontSize: 11,
    color: '#3A3A3C',
    textTransform: 'capitalize',
    fontWeight: '500',
    textAlign: 'center',
  },
  emptyLabel: {
    position: 'absolute',
    bottom: 14,
    left: 0,
    right: 0,
    alignItems: 'center',
  },
  emptyLabelText: {
    fontSize: 12,
    color: '#6C6860',
    fontStyle: 'italic',
  },
});
