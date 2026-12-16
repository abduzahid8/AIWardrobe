/**
 * Multi-Item Mannequin Compositor & Renderer (R2 & R3)
 *
 * Pure ESM + sharp + sculpted parametric SVG mannequin renderer + RGBA contour warper.
 * Zero top-level supabase.js import.
 *
 * Features:
 *   1. Sculpted atelier-grade parametric SVG mannequin (768x1024) driven by MannequinSpec
 *      landmarks, proportions, bodyType, genderPresentation, and skin appearance:
 *      continuous neck-to-foot cubic-Bezier silhouette, proportional cranial/jawline head,
 *      seamless deltoid-to-hand limbs, volumetric 3D studio shading, and cuff-emerging hands.
 *   2. Parallel garment prep: adaptive local-background studio matting (with drop-shadow and
 *      interior armpit/inner-leg pocket cleanup), 2-pass color decontamination & alpha feathering,
 *      model-head sanitization, sleeve/cuff & lapel V-opening geometry detection.
 *   3. Fast raw-RGBA horizontal scanline contour warping so tops, layers, dresses, and bottoms
 *      genuinely drape and conform to each user's derived chest/waist/hip/thigh silhouette.
 *   4. Collar-safe landmark alignment, open-blazer inner-top reveal, tucked/untucked waist
 *      clipping, 3/4 perspective footwear alignment, silhouette contact shadows, and strict
 *      z-order compositing in a single sharp pass.
 *   5. LRU caches (mannequinBaseCache: 64, garmentPrepCache: 256) + SSRF guards.
 */

import sharp from 'sharp';
import crypto from 'node:crypto';
import { loadSafeImageBuffer, validateRemoteImageUrl } from './mannequinDeriver.js';

export { validateRemoteImageUrl };

const DEFAULT_WIDTH = 768;
const DEFAULT_HEIGHT = 1024;
const MAX_INPUT_PIXELS = 16_000_000;

const MANNEQUIN_BASE_CACHE_MAX = 64;
const GARMENT_PREP_CACHE_MAX = 256;

const mannequinBaseCache = new Map();
const garmentPrepCache = new Map();
const inFlightMannequinBase = new Map();
const inFlightGarmentPrep = new Map();
const inFlightRender = new Map();

const VALID_SLOTS = new Set(['top', 'layer', 'bottom', 'dress', 'shoes', 'accessory']);

const FIT_INTENT_EASE = {
  compression: 0.94,
  slim: 0.98,
  regular: 1.04,
  relaxed: 1.11,
  oversized: 1.20,
};

function clamp(v, min, max) {
  if (min > max) return min;
  return Math.max(min, Math.min(max, v));
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function smoothstep(edge0, edge1, x) {
  const t = clamp((x - edge0) / Math.max(1e-6, edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function round1(v) {
  return Math.round(v * 10) / 10;
}

function round3(v) {
  return Math.round(v * 1000) / 1000;
}

function sanitizeHex(hex, fallback) {
  if (typeof hex === 'string' && /^#[0-9a-fA-F]{6}$/.test(hex.trim())) {
    return hex.trim().toUpperCase();
  }
  return fallback;
}

function hexToRgb(hex) {
  const clean = sanitizeHex(hex, '#D8C8B8').slice(1);
  return [
    parseInt(clean.slice(0, 2), 16),
    parseInt(clean.slice(2, 4), 16),
    parseInt(clean.slice(4, 6), 16),
  ];
}

function rgbToHex(r, g, b) {
  const h = (n) => clamp(Math.round(n), 0, 255).toString(16).padStart(2, '0');
  return `#${h(r)}${h(g)}${h(b)}`.toUpperCase();
}

function mixHex(hexA, hexB, t) {
  const [r1, g1, b1] = hexToRgb(hexA);
  const [r2, g2, b2] = hexToRgb(hexB);
  const u = clamp(t, 0, 1);
  return rgbToHex(lerp(r1, r2, u), lerp(g1, g2, u), lerp(b1, b2, u));
}

function deriveStudioSkinPalette(skinBase, skinShadow, skinHighlight) {
  const [sr, sg, sb] = hexToRgb(skinShadow);
  const [hr, hg, hb] = hexToRgb(skinHighlight);
  const [br, bg, bb] = hexToRgb(skinBase);
  const baseLuma = 0.299 * br + 0.587 * bg + 0.114 * bb;

  // Deep shadow for under-chin AO, inner thigh occlusion, and sleeve-cuff AO
  const deepFactor = baseLuma < 90 ? 0.68 : 0.76;
  const deepShadow = rgbToHex(sr * deepFactor, sg * (deepFactor - 0.02), sb * (deepFactor - 0.03));

  // Soft upper-left key specular highlight
  const specLift = baseLuma > 210 ? 0.14 : 0.22;
  const specHighlight = rgbToHex(
    lerp(hr, 255, specLift),
    lerp(hg, 250, specLift),
    lerp(hb, 245, specLift)
  );

  // Subtle warm-ivory studio bounce rim on the shadow edge
  const rimLight = mixHex(skinBase, '#F2EDE6', baseLuma < 110 ? 0.26 : 0.34);
  const midShadow = mixHex(skinBase, skinShadow, 0.55);

  return {
    base: skinBase,
    shadow: skinShadow,
    highlight: skinHighlight,
    specHighlight,
    midShadow,
    deepShadow,
    rimLight,
  };
}

function createCodedError(message, statusCode = 422, code = 'render_error') {
  const err = new Error(message);
  err.statusCode = statusCode;
  err.code = code;
  return err;
}

function lruGet(map, key) {
  if (!map.has(key)) return undefined;
  const val = map.get(key);
  map.delete(key);
  map.set(key, val);
  return val;
}

function lruSet(map, key, val, max) {
  if (map.has(key)) map.delete(key);
  else if (map.size >= max) {
    const oldest = map.keys().next().value;
    map.delete(oldest);
  }
  map.set(key, val);
}

// ─── Shared Anatomical Model & Sculpted Studio Mannequin SVG (768x1024) ──────

function pt(normPt, W, H, fallbackX = 0.5, fallbackY = 0.5) {
  const nx = Number.isFinite(normPt?.x) ? clamp(normPt.x, 0.02, 0.98) : fallbackX;
  const ny = Number.isFinite(normPt?.y) ? clamp(normPt.y, 0.02, 0.98) : fallbackY;
  return { x: nx * W, y: ny * H };
}

/**
 * Single source of truth for mannequin anatomical landmarks, radii, and smooth
 * horizontal cross-section width samplers (used by both SVG renderer and RGBA contour warper).
 */
export function computeMannequinAnatomy(spec, width = DEFAULT_WIDTH, height = DEFAULT_HEIGHT, renderOpts = {}) {
  const W = clamp(Math.round(width || DEFAULT_WIDTH), 256, 1024);
  const H = clamp(Math.round(height || DEFAULT_HEIGHT), 256, 1365);

  const lm = spec?.landmarks || {};
  const props = spec?.proportions || {};
  const app = spec?.appearance || {};
  const bodyType = spec?.bodyType || 'average';
  const gender = spec?.genderPresentation || 'neutral';
  const isFemale = gender === 'female' || bodyType === 'hourglass' || bodyType === 'pear';
  const isMale = !isFemale && (gender === 'male' || bodyType === 'mesomorph');

  const skinBase = sanitizeHex(app.skinToneHex, '#D8C8B8');
  const skinShadow = sanitizeHex(app.skinShadowHex, '#B6A391');
  const skinHighlight = sanitizeHex(app.skinHighlightHex, '#EADFD4');
  const palette = deriveStudioSkinPalette(skinBase, skinShadow, skinHighlight);

  const rawCrown = pt(lm.crown, W, H, 0.5, 0.058);
  const rawChin = pt(lm.chin, W, H, 0.5, 0.180);
  const rawNeckBase = pt(lm.neckBase, W, H, 0.5, 0.214);
  let lSh = pt(lm.leftShoulder, W, H, 0.35, 0.244);
  let rSh = pt(lm.rightShoulder, W, H, 0.65, 0.244);
  const chestC = pt(lm.chestCenter, W, H, 0.5, 0.322);
  let lWaist = pt(lm.leftWaist, W, H, 0.40, 0.422);
  let rWaist = pt(lm.rightWaist, W, H, 0.60, 0.422);
  let lHip = pt(lm.leftHip, W, H, 0.37, 0.512);
  let rHip = pt(lm.rightHip, W, H, 0.63, 0.512);
  const pelvis = pt(lm.pelvisCenter, W, H, 0.5, 0.534);
  let lElb = pt(lm.leftElbow, W, H, 0.30, 0.392);
  let rElb = pt(lm.rightElbow, W, H, 0.70, 0.392);
  let lWri = pt(lm.leftWrist, W, H, 0.285, 0.535);
  let rWri = pt(lm.rightWrist, W, H, 0.715, 0.535);
  let lKnee = pt(lm.leftKnee, W, H, 0.43, 0.730);
  let rKnee = pt(lm.rightKnee, W, H, 0.57, 0.730);
  let lAnk = pt(lm.leftAnkle, W, H, 0.44, 0.895);
  let rAnk = pt(lm.rightAnkle, W, H, 0.56, 0.895);
  let lFoot = pt(lm.leftFoot, W, H, 0.43, 0.942);
  let rFoot = pt(lm.rightFoot, W, H, 0.57, 0.942);

  const footFloorY = Math.max(lFoot.y, rFoot.y);
  const figH = Math.max(H * 0.66, footFloorY - rawCrown.y);

  // Proportional human cranial canon (~1/7.4 stature), preventing pinheads on broader builds
  const headH = clamp(rawChin.y - rawCrown.y, figH * 0.124, figH * 0.145);
  const minNeckLen = headH * 0.22;
  const neckBase = { x: rawNeckBase.x, y: rawNeckBase.y };
  const chinY = Math.min(rawChin.y, neckBase.y - minNeckLen);
  const crownY = Math.max(H * 0.022, chinY - headH);
  const effectiveHeadH = Math.max(32, chinY - crownY);
  const headCx = (rawCrown.x + rawChin.x) / 2;
  const crown = { x: headCx, y: crownY };
  const chin = { x: headCx, y: chinY };
  const headRx = clamp(effectiveHeadH * (isFemale ? 0.378 : 0.392), W * 0.044, W * 0.072);

  // Enforce smooth, natural trapezius slope & bounded shoulder asymmetry (no dislocated ledges)
  const shMidY = Math.max((lSh.y + rSh.y) / 2, neckBase.y + figH * 0.028);
  const maxTiltPx = figH * 0.011;
  const halfTiltPx = clamp((rSh.y - lSh.y) / 2, -maxTiltPx / 2, maxTiltPx / 2);
  lSh = { x: lSh.x, y: shMidY - halfTiltPx };
  rSh = { x: rSh.x, y: shMidY + halfTiltPx };

  const torsoCx = (lSh.x + rSh.x) / 2;
  const rawShoulderSpan = Math.max(W * 0.14, rSh.x - lSh.x);

  // Anatomical neck width proportional to cranium and shoulder frame
  const neckHalfW = clamp(
    Math.min(headRx * (isFemale ? 0.45 : isMale ? 0.55 : 0.50), rawShoulderSpan * 0.22),
    W * 0.021,
    W * 0.042
  );

  // Body-type nuanced chest/ribcage half-width
  const chestBoost =
    bodyType === 'mesomorph' ? 1.02 : bodyType === 'endomorph' ? 1.04 : bodyType === 'ectomorph' ? 0.97 : 1.0;
  let chestHalfW = clamp(
    (((props.chestWidthRatio || 0.21) * figH) / 2) * chestBoost,
    rawShoulderSpan * 0.36,
    rawShoulderSpan * 0.48
  );

  // Keep waist & hip vertically ordered and cleanly symmetric around torsoCx
  const waistY = clamp((lWaist.y + rWaist.y) / 2, chestC.y + figH * 0.055, pelvis.y - figH * 0.05);
  const hipY = clamp((lHip.y + rHip.y) / 2, waistY + figH * 0.055, pelvis.y + figH * 0.015);
  lWaist = { x: lWaist.x, y: waistY };
  rWaist = { x: rWaist.x, y: waistY };
  lHip = { x: lHip.x, y: hipY };
  rHip = { x: rHip.x, y: hipY };

  const waistHalfW = Math.max(W * 0.055, (rWaist.x - lWaist.x) / 2);
  const hipHalfW = Math.max(W * 0.068, (rHip.x - lHip.x) / 2);

  // Limb thicknesses scaled smoothly by build
  const limbScale =
    bodyType === 'endomorph' ? 1.13 : bodyType === 'mesomorph' ? 1.05 : bodyType === 'ectomorph' ? 0.90 : 1.0;
  let armUpperR = clamp(rawShoulderSpan * 0.095 * limbScale, W * 0.015, W * 0.036);
  let armElbowR = armUpperR * 0.80;
  let armForearmR = armUpperR * 0.82;
  let armWristR = clamp(armUpperR * 0.52, W * 0.009, W * 0.021);

  let thighHalfW = clamp((((props.thighWidthRatio || 0.10) * figH) / 2) * limbScale, hipHalfW * 0.36, hipHalfW * 0.52);
  let kneeHalfW = clamp(thighHalfW * (isFemale ? 0.58 : 0.62), W * 0.016, W * 0.044);
  let calfHalfW = clamp(kneeHalfW * (isFemale ? 0.97 : 1.05), W * 0.015, W * 0.044);
  let ankleHalfW = clamp(thighHalfW * (isFemale ? 0.34 : 0.39), W * 0.011, W * 0.026);

  // Ensure natural standing leg stance under hip sockets (never colliding inner knees)
  const minStanceHalf = Math.max(thighHalfW * 0.94, kneeHalfW + 8);
  const naturalKneeOffset = clamp(hipHalfW * 0.45, minStanceHalf, hipHalfW * 0.58);
  const naturalAnkOffset = clamp(hipHalfW * 0.41, ankleHalfW + 14, hipHalfW * 0.54);
  lKnee = { x: Math.min(lKnee.x, pelvis.x - minStanceHalf * 0.92), y: lKnee.y };
  rKnee = { x: Math.max(rKnee.x, pelvis.x + minStanceHalf * 0.92), y: rKnee.y };
  if (rKnee.x - lKnee.x < minStanceHalf * 1.85) {
    lKnee = { x: pelvis.x - naturalKneeOffset, y: lKnee.y };
    rKnee = { x: pelvis.x + naturalKneeOffset, y: rKnee.y };
  }
  if (rAnk.x - lAnk.x < ankleHalfW * 2.5 + 16) {
    lAnk = { x: pelvis.x - naturalAnkOffset, y: lAnk.y };
    rAnk = { x: pelvis.x + naturalAnkOffset, y: rAnk.y };
  }
  lFoot = { x: lAnk.x - ankleHalfW * 0.25, y: lFoot.y };
  rFoot = { x: rAnk.x + ankleHalfW * 0.25, y: rFoot.y };

  // Natural relaxed arm hang outside hips so arms never intersect wider curvy/endomorph hips
  const hipClearLeft = Math.min(lHip.x - armWristR * 1.45 - 8, lSh.x - armUpperR * 0.5);
  const hipClearRight = Math.max(rHip.x + armWristR * 1.45 + 8, rSh.x + armUpperR * 0.5);
  lElb = {
    x: clamp(Math.min(lElb.x, lSh.x - armUpperR * 0.55), hipClearLeft - 14, lSh.x - armUpperR * 0.35),
    y: clamp(lElb.y, chestC.y + 18, waistY + 12),
  };
  rElb = {
    x: clamp(Math.max(rElb.x, rSh.x + armUpperR * 0.55), rSh.x + armUpperR * 0.35, hipClearRight + 14),
    y: clamp(rElb.y, chestC.y + 18, waistY + 12),
  };
  lWri = {
    x: clamp(Math.min(lWri.x, hipClearLeft), hipClearLeft - 12, hipClearLeft + 4),
    y: clamp(lWri.y, pelvis.y - 6, pelvis.y + figH * 0.05),
  };
  rWri = {
    x: clamp(Math.max(rWri.x, hipClearRight), hipClearRight - 4, hipClearRight + 12),
    y: clamp(rWri.y, pelvis.y - 6, pelvis.y + figH * 0.05),
  };

  // Optional short-sleeve guide so bare forearms emerge squarely from short-sleeve openings
  const ssg = renderOpts?.shortSleeveGuide;
  if (ssg && Number.isFinite(ssg.leftX) && Number.isFinite(ssg.rightX)) {
    lElb = { ...lElb, x: lerp(lElb.x, ssg.leftX, 0.55) };
    rElb = { ...rElb, x: lerp(rElb.x, ssg.rightX, 0.55) };
    lWri = { ...lWri, x: Math.min(lWri.x, lElb.x + 4) };
    rWri = { ...rWri, x: Math.max(rWri.x, rElb.x - 4) };
  }

  // Save anatomical (un-tucked) body landmarks for garment contour warping before clothing-occlusion tucking
  const anatomical = {
    torsoCx,
    pelvisX: pelvis.x,
    neckBaseY: neckBase.y,
    shoulderY: shMidY,
    chestY: chestC.y,
    waistY,
    hipY,
    pelvisY: pelvis.y,
    kneeY: (lKnee.y + rKnee.y) / 2,
    ankleY: (lAnk.y + rAnk.y) / 2,
    shoulderHalfW: rawShoulderSpan / 2,
    chestHalfW,
    waistHalfW,
    hipHalfW,
    thighOuterHalfW: Math.max(hipHalfW * 0.94, Math.abs(lKnee.x - pelvis.x) + thighHalfW),
    kneeOuterHalfW: (rKnee.x - lKnee.x) / 2 + kneeHalfW,
    ankleOuterHalfW: (rAnk.x - lAnk.x) / 2 + ankleHalfW,
    thighHalfW,
    kneeHalfW,
    ankleHalfW,
  };

  // When sleeved upper garments are worn, smoothly tuck bare mannequin shoulders inside garment envelope
  let renderLSh = lSh;
  let renderRSh = rSh;
  let renderChestHalfW = chestHalfW;
  const ue = renderOpts?.upperBodyEnvelope;
  if (ue && Number.isFinite(ue.shoulderTopY)) {
    renderLSh = {
      x: Math.max(lSh.x, ue.innerLeftX),
      y: Math.max(lSh.y, ue.shoulderTopY),
    };
    renderRSh = {
      x: Math.min(rSh.x, ue.innerRightX),
      y: Math.max(rSh.y, ue.shoulderTopY),
    };
    renderChestHalfW = Math.min(chestHalfW, Math.max(24, (renderRSh.x - renderLSh.x) * 0.44));
  }

  // When trousers are worn, align lower legs cleanly inside trouser channels
  const tr = renderOpts?.trouserLegs;
  if (tr && Number.isFinite(tr.leftCenterX) && Number.isFinite(tr.rightCenterX)) {
    const legHalfSafe = Math.max(7, (tr.halfW || 24) * 0.72);
    const hemL = Number.isFinite(tr.hemLeftCenterX) ? tr.hemLeftCenterX : tr.leftCenterX;
    const hemR = Number.isFinite(tr.hemRightCenterX) ? tr.hemRightCenterX : tr.rightCenterX;
    lKnee = { ...lKnee, x: lerp(tr.leftCenterX, hemL, 0.35) };
    rKnee = { ...rKnee, x: lerp(tr.rightCenterX, hemR, 0.35) };
    lAnk = { ...lAnk, x: hemL };
    rAnk = { ...rAnk, x: hemR };
    lFoot = { ...lFoot, x: hemL - legHalfSafe * 0.12 };
    rFoot = { ...rFoot, x: hemR + legHalfSafe * 0.12 };
    thighHalfW = Math.min(thighHalfW, legHalfSafe * 1.05);
    kneeHalfW = Math.min(kneeHalfW, legHalfSafe * 0.86);
    calfHalfW = Math.min(calfHalfW, legHalfSafe * 0.84);
    ankleHalfW = Math.min(ankleHalfW, legHalfSafe * 0.65);
  }

  const crotchY = clamp(pelvis.y + figH * 0.022, hipY + 10, Math.min(lKnee.y, rKnee.y) - 36);
  const archHalfW = clamp(hipHalfW * 0.048, 3.5, 10);

  /**
   * Smooth anatomical torso half-width at any canvas Y (neck -> shoulders -> chest -> waist -> hip -> mid-thigh).
   */
  const sampleTorsoHalfWidth = (y) => {
    const a = anatomical;
    if (y <= a.neckBaseY) return neckHalfW;
    if (y <= a.shoulderY) {
      return lerp(neckHalfW, a.shoulderHalfW, smoothstep(a.neckBaseY, a.shoulderY, y));
    }
    if (y <= a.chestY) {
      return lerp(a.shoulderHalfW, a.chestHalfW, smoothstep(a.shoulderY, a.chestY, y));
    }
    if (y <= a.waistY) {
      return lerp(a.chestHalfW, a.waistHalfW, smoothstep(a.chestY, a.waistY, y));
    }
    if (y <= a.hipY) {
      return lerp(a.waistHalfW, a.hipHalfW, smoothstep(a.waistY, a.hipY, y));
    }
    const midThighY = a.hipY + (a.kneeY - a.hipY) * 0.45;
    if (y <= midThighY) {
      return lerp(a.hipHalfW, a.hipHalfW * 0.90, smoothstep(a.hipY, midThighY, y));
    }
    return lerp(a.hipHalfW * 0.90, a.kneeOuterHalfW, smoothstep(midThighY, a.kneeY, y));
  };

  /**
   * Smooth anatomical lower-body outer half-width at any canvas Y (waist -> hip -> thigh -> knee -> ankle).
   */
  const sampleLowerBodyOuterHalfWidth = (y) => {
    const a = anatomical;
    if (y <= a.waistY) return a.waistHalfW;
    if (y <= a.hipY) {
      return lerp(a.waistHalfW, a.hipHalfW, smoothstep(a.waistY, a.hipY, y));
    }
    const upperThighY = a.hipY + (a.kneeY - a.hipY) * 0.24;
    if (y <= upperThighY) {
      return lerp(a.hipHalfW, a.thighOuterHalfW, smoothstep(a.hipY, upperThighY, y));
    }
    if (y <= a.kneeY) {
      return lerp(a.thighOuterHalfW, a.kneeOuterHalfW, smoothstep(upperThighY, a.kneeY, y));
    }
    return lerp(a.kneeOuterHalfW, a.ankleOuterHalfW, smoothstep(a.kneeY, a.ankleY, y));
  };

  return {
    W,
    H,
    bodyType,
    gender,
    isFemale,
    isMale,
    palette,
    crown,
    chin,
    neckBase,
    lSh: renderLSh,
    rSh: renderRSh,
    rawLSh: lSh,
    rawRSh: rSh,
    chestC,
    lWaist,
    rWaist,
    lHip,
    rHip,
    pelvis,
    lElb,
    rElb,
    lWri,
    rWri,
    lKnee,
    rKnee,
    lAnk,
    rAnk,
    lFoot,
    rFoot,
    torsoCx,
    shoulderSpan: rawShoulderSpan,
    headH: effectiveHeadH,
    headRx,
    neckHalfW,
    chestHalfW: renderChestHalfW,
    waistHalfW,
    hipHalfW,
    armUpperR,
    armElbowR,
    armForearmR,
    armWristR,
    thighHalfW,
    kneeHalfW,
    calfHalfW,
    ankleHalfW,
    crotchY,
    archHalfW,
    footFloorY,
    figH,
    anatomical,
    sampleTorsoHalfWidth,
    sampleLowerBodyOuterHalfWidth,
  };
}

/**
 * Build a refined sculpted mannequin hand path oriented in local coordinates (origin at wrist center,
 * pointing downward along +Y). `sideSign = -1` for viewer's left hand (thumb on inner +X side),
 * `sideSign = +1` for viewer's right hand (thumb on inner -X side).
 */
function buildSculptedHandLocalPath(wristR, handLen, sideSign, cuffTuckPx = 0) {
  // Inner side faces the torso (-sideSign)
  const inSign = -sideSign;
  const outSign = sideSign;
  const wIn = inSign * wristR * 0.94;
  const wOut = outSign * wristR * 0.94;
  const palmIn = inSign * wristR * 1.18;
  const palmOut = outSign * wristR * 1.24;
  const thumbTipX = inSign * wristR * 1.48;
  const thumbTipY = handLen * 0.50;
  const thumbWebX = inSign * wristR * 0.72;
  const thumbWebY = handLen * 0.54;
  const fingerTipX = inSign * wristR * 0.14;
  const fingerTipY = handLen;
  const pinkyY = handLen * 0.76;

  return [
    `M ${round1(wIn)} ${round1(-cuffTuckPx)}`,
    `L ${round1(wOut)} ${round1(-cuffTuckPx)}`,
    `C ${round1(wOut)} ${round1(handLen * 0.10)} ${round1(palmOut * 1.04)} ${round1(handLen * 0.24)} ${round1(palmOut)} ${round1(handLen * 0.38)}`,
    `C ${round1(palmOut * 0.98)} ${round1(handLen * 0.56)} ${round1(outSign * wristR * 0.98)} ${round1(pinkyY)} ${round1(outSign * wristR * 0.55)} ${round1(handLen * 0.90)}`,
    `Q ${round1(outSign * wristR * 0.18)} ${round1(fingerTipY + 2)} ${round1(fingerTipX)} ${round1(fingerTipY)}`,
    `C ${round1(inSign * wristR * 0.52)} ${round1(handLen * 0.94)} ${round1(thumbWebX)} ${round1(handLen * 0.74)} ${round1(thumbWebX)} ${round1(thumbWebY)}`,
    `Q ${round1(inSign * wristR * 1.05)} ${round1(handLen * 0.60)} ${round1(thumbTipX)} ${round1(thumbTipY)}`,
    `C ${round1(inSign * wristR * 1.56)} ${round1(handLen * 0.34)} ${round1(palmIn * 1.08)} ${round1(handLen * 0.20)} ${round1(wIn)} ${round1(handLen * 0.04)}`,
    `Z`,
  ].join(' ');
}

/**
 * Render a refined, sculpted, atelier-grade anatomical studio mannequin SVG matching
 * MannequinSpec landmarks, proportions, bodyType, genderPresentation, and appearance.
 */
export function renderMannequinSvg(spec, width = DEFAULT_WIDTH, height = DEFAULT_HEIGHT, renderOpts = {}) {
  const a = computeMannequinAnatomy(spec, width, height, renderOpts);
  const {
    W,
    H,
    isFemale,
    isMale,
    palette,
    crown,
    chin,
    neckBase,
    lSh,
    rSh,
    chestC,
    lWaist,
    rWaist,
    lHip,
    rHip,
    pelvis,
    lElb,
    rElb,
    lWri,
    rWri,
    lKnee,
    rKnee,
    lAnk,
    rAnk,
    lFoot,
    rFoot,
    torsoCx,
    shoulderSpan,
    headH,
    headRx,
    neckHalfW,
    chestHalfW,
    armUpperR,
    armElbowR,
    armForearmR,
    armWristR,
    kneeHalfW,
    calfHalfW,
    ankleHalfW,
    crotchY,
    archHalfW,
    footFloorY,
    figH,
  } = a;

  const armMode = renderOpts?.armMode || 'full'; // 'full' | 'cuff_hands_only'
  const showFullArms = armMode !== 'cuff_hands_only';

  // Key vertical landmarks for continuous body silhouette
  const neckTopY = chin.y - headH * 0.14;
  const neckMidY = lerp(chin.y, neckBase.y, 0.50);
  const axillaY = lSh.y + (chestC.y - lSh.y) * 0.78;
  const lChestX = torsoCx - chestHalfW;
  const rChestX = torsoCx + chestHalfW;
  const waistY = (lWaist.y + rWaist.y) / 2;
  const hipY = (lHip.y + rHip.y) / 2;
  const calfLY = lKnee.y + (lAnk.y - lKnee.y) * 0.36;
  const calfRY = rKnee.y + (rAnk.y - rKnee.y) * 0.36;

  // Deltoid shoulder outer curvature points (smooth rounded shoulder slope, ZERO sharp corners)
  const lDeltX = lSh.x;
  const rDeltX = rSh.x;
  const lDeltY = lSh.y + armUpperR * 0.56;
  const rDeltY = rSh.y + armUpperR * 0.56;

  // Foot & lower-leg contours
  const lKneeOuterX = lKnee.x - kneeHalfW;
  const lKneeInnerX = lKnee.x + kneeHalfW * 0.92;
  const rKneeOuterX = rKnee.x + kneeHalfW;
  const rKneeInnerX = rKnee.x - kneeHalfW * 0.92;

  const lCalfOuterX = (lKnee.x + lAnk.x) * 0.5 - calfHalfW * 1.02;
  const lCalfInnerX = (lKnee.x + lAnk.x) * 0.5 + calfHalfW * 0.96;
  const rCalfOuterX = (rKnee.x + rAnk.x) * 0.5 + calfHalfW * 1.02;
  const rCalfInnerX = (rKnee.x + rAnk.x) * 0.5 - calfHalfW * 0.96;

  const lAnkOuterX = lAnk.x - ankleHalfW;
  const lAnkInnerX = lAnk.x + ankleHalfW * 0.92;
  const rAnkOuterX = rAnk.x + ankleHalfW;
  const rAnkInnerX = rAnk.x - ankleHalfW * 0.92;

  const lFootOuterX = lFoot.x - ankleHalfW * 1.50;
  const lFootInnerX = lFoot.x + ankleHalfW * 1.05;
  const rFootOuterX = rFoot.x + ankleHalfW * 1.50;
  const rFootInnerX = rFoot.x - ankleHalfW * 1.05;

  const hipCurveOut = isFemale ? 4.5 : 1.5;

  // ONE CONTINUOUS UNIFIED BODY SILHOUETTE (Neck -> Trapezius -> Deltoid -> Torso -> Hips -> Legs -> Feet -> Smooth Crotch Arch)
  // Eliminates ALL neck seams, sharp shoulder ledges, and flat horizontal crotch shelves!
  const unifiedBodyPath = [
    // Start top-left of neck (tucked seamlessly behind chin/jaw)
    `M ${round1(crown.x - neckHalfW * 0.88)} ${round1(neckTopY)}`,
    // Left neck concave taper to neck base
    `C ${round1(crown.x - neckHalfW * 0.84)} ${round1(neckMidY)} ${round1(neckBase.x - neckHalfW * 0.95)} ${round1(neckBase.y - 6)} ${round1(neckBase.x - neckHalfW * 1.10)} ${round1(neckBase.y + 2)}`,
    // Left trapezius smoothly sweeping into rounded deltoid shoulder (flush with arm deltoid top — zero step!)
    `C ${round1(neckBase.x - neckHalfW * 1.65)} ${round1(neckBase.y + 12)} ${round1(lDeltX + shoulderSpan * 0.14)} ${round1(lSh.y - 1)} ${round1(lDeltX)} ${round1(lDeltY)}`,
    // Left deltoid down into axilla & chest/ribcage
    `C ${round1(lDeltX - 1)} ${round1(lDeltY + 18)} ${round1(lChestX - 3)} ${round1(axillaY)} ${round1(lChestX)} ${round1(chestC.y)}`,
    // Left ribcage smoothly tapering into waist
    `C ${round1(lChestX)} ${round1(lerp(chestC.y, waistY, 0.48))} ${round1(lWaist.x)} ${round1(lerp(chestC.y, waistY, 0.70))} ${round1(lWaist.x)} ${round1(waistY)}`,
    // Left waist flowing smoothly into curved iliac crest & hip (C1 vertical tangent at hip apex — zero sharp peak!)
    `C ${round1(lWaist.x)} ${round1(lerp(waistY, hipY, 0.42))} ${round1(lHip.x)} ${round1(lerp(waistY, hipY, 0.62))} ${round1(lHip.x)} ${round1(hipY)}`,
    // Left hip flowing continuously down outer thigh to outer knee (symmetric vertical tangent exiting hip)
    `C ${round1(lHip.x)} ${round1(lerp(hipY, lKnee.y, 0.30))} ${round1(lKneeOuterX - 4)} ${round1(lerp(hipY, lKnee.y, 0.72))} ${round1(lKneeOuterX)} ${round1(lKnee.y)}`,
    // Left outer knee -> outer calf -> outer ankle
    `C ${round1(lCalfOuterX - 2)} ${round1(calfLY - 10)} ${round1(lCalfOuterX - 1)} ${round1(calfLY + 28)} ${round1(lAnkOuterX)} ${round1(lAnk.y)}`,
    // Left front-facing grounded sculpted foot
    `C ${round1(lAnkOuterX - 2.5)} ${round1(lerp(lAnk.y, lFoot.y, 0.52))} ${round1(lFootOuterX - 2)} ${round1(lFoot.y - 6)} ${round1(lFootOuterX + 3)} ${round1(lFoot.y - 1)}`,
    `Q ${round1(lFoot.x - ankleHalfW * 0.2)} ${round1(lFoot.y + 3.5)} ${round1(lFootInnerX - 2)} ${round1(lFoot.y - 1)}`,
    `C ${round1(lFootInnerX + 2)} ${round1(lFoot.y - 7)} ${round1(lAnkInnerX + 1)} ${round1(lerp(lAnk.y, lFoot.y, 0.45))} ${round1(lAnkInnerX)} ${round1(lAnk.y)}`,
    // Left inner ankle -> medial calf curve -> inner knee
    `C ${round1(lCalfInnerX + 2)} ${round1(calfLY + 24)} ${round1(lCalfInnerX + 3)} ${round1(calfLY - 10)} ${round1(lKneeInnerX)} ${round1(lKnee.y)}`,
    // Left inner knee -> inner thigh -> smooth rounded crotch arch
    `C ${round1(lKneeInnerX + 2)} ${round1(lerp(lKnee.y, crotchY, 0.34))} ${round1(pelvis.x - archHalfW - 4)} ${round1(lerp(crotchY, lKnee.y, 0.30))} ${round1(pelvis.x - archHalfW)} ${round1(crotchY + 4)}`,
    `Q ${round1(pelvis.x)} ${round1(crotchY - 3)} ${round1(pelvis.x + archHalfW)} ${round1(crotchY + 4)}`,
    // Right inner thigh -> right inner knee
    `C ${round1(pelvis.x + archHalfW + 4)} ${round1(lerp(crotchY, rKnee.y, 0.30))} ${round1(rKneeInnerX - 2)} ${round1(lerp(rKnee.y, crotchY, 0.34))} ${round1(rKneeInnerX)} ${round1(rKnee.y)}`,
    // Right inner knee -> right medial calf -> right inner ankle
    `C ${round1(rCalfInnerX - 3)} ${round1(calfRY - 10)} ${round1(rCalfInnerX - 2)} ${round1(calfRY + 24)} ${round1(rAnkInnerX)} ${round1(rAnk.y)}`,
    // Right front-facing grounded sculpted foot
    `C ${round1(rAnkInnerX - 1)} ${round1(lerp(rAnk.y, rFoot.y, 0.45))} ${round1(rFootInnerX - 2)} ${round1(rFoot.y - 7)} ${round1(rFootInnerX + 2)} ${round1(rFoot.y - 1)}`,
    `Q ${round1(rFoot.x + ankleHalfW * 0.2)} ${round1(rFoot.y + 3.5)} ${round1(rFootOuterX - 3)} ${round1(rFoot.y - 1)}`,
    `C ${round1(rFootOuterX + 2)} ${round1(rFoot.y - 6)} ${round1(rAnkOuterX + 2.5)} ${round1(lerp(rAnk.y, rFoot.y, 0.52))} ${round1(rAnkOuterX)} ${round1(rAnk.y)}`,
    // Right outer ankle -> outer calf -> outer knee
    `C ${round1(rCalfOuterX + 1)} ${round1(calfRY + 28)} ${round1(rCalfOuterX + 2)} ${round1(calfRY - 10)} ${round1(rKneeOuterX)} ${round1(rKnee.y)}`,
    // Right outer knee -> outer thigh -> hip (C1 vertical tangent at hip apex)
    `C ${round1(rKneeOuterX + 4)} ${round1(lerp(hipY, rKnee.y, 0.72))} ${round1(rHip.x)} ${round1(lerp(hipY, rKnee.y, 0.30))} ${round1(rHip.x)} ${round1(hipY)}`,
    // Right hip -> waist
    `C ${round1(rHip.x)} ${round1(lerp(waistY, hipY, 0.62))} ${round1(rWaist.x)} ${round1(lerp(waistY, hipY, 0.42))} ${round1(rWaist.x)} ${round1(waistY)}`,
    // Right waist -> ribcage/chest
    `C ${round1(rWaist.x)} ${round1(lerp(chestC.y, waistY, 0.70))} ${round1(rChestX)} ${round1(lerp(chestC.y, waistY, 0.48))} ${round1(rChestX)} ${round1(chestC.y)}`,
    // Right chest -> axilla -> deltoid shoulder
    `C ${round1(rChestX + 3)} ${round1(axillaY)} ${round1(rDeltX + 1)} ${round1(rDeltY + 18)} ${round1(rDeltX)} ${round1(rDeltY)}`,
    // Right deltoid -> trapezius -> neck base
    `C ${round1(rDeltX - shoulderSpan * 0.14)} ${round1(rSh.y - 1)} ${round1(neckBase.x + neckHalfW * 1.65)} ${round1(neckBase.y + 12)} ${round1(neckBase.x + neckHalfW * 1.10)} ${round1(neckBase.y + 2)}`,
    // Right neck taper back to top-right neck
    `C ${round1(neckBase.x + neckHalfW * 0.95)} ${round1(neckBase.y - 6)} ${round1(crown.x + neckHalfW * 0.84)} ${round1(neckMidY)} ${round1(crown.x + neckHalfW * 0.88)} ${round1(neckTopY)}`,
    `Z`,
  ].join(' ');

  // Sculpted anatomical arm + integrated sculpted hand (deltoid cap sits flush inside trapezius tangent — zero shoulder hump!)
  const buildSculptedArmPath = (sh, elb, wri, sign) => {
    const inS = -sign;
    const outS = sign;
    const deltoidApexX = sh.x + inS * armUpperR * 0.28;
    const shInnerX = sh.x + inS * armUpperR * 0.98;
    const shOuterX = sh.x + outS * armUpperR * 0.62;
    const shTopY = sh.y + 2.5;
    const shMidY = sh.y + armUpperR * 0.84;

    const bicepY = lerp(shMidY, elb.y, 0.48);
    const bicepOuterX = lerp(shOuterX, elb.x + outS * armElbowR, 0.42) + outS * armUpperR * 0.14;
    const bicepInnerX = lerp(shInnerX, elb.x + inS * armElbowR, 0.48) + inS * armUpperR * 0.04;

    const elbOuterX = elb.x + outS * armElbowR * 0.94;
    const elbInnerX = elb.x + inS * armElbowR * 0.92;

    const forearmY = lerp(elb.y, wri.y, 0.28);
    const forearmOuterX = lerp(elbOuterX, wri.x + outS * armWristR, 0.26) + outS * armForearmR * 0.16;
    const forearmInnerX = lerp(elbInnerX, wri.x + inS * armWristR, 0.28) + inS * armForearmR * 0.08;

    const wriOuterX = wri.x + outS * armWristR * 0.94;
    const wriInnerX = wri.x + inS * armWristR * 0.94;

    const handLen = clamp(figH * 0.088, 48, 84);
    const palmOut = wri.x + outS * armWristR * 1.24;
    const palmIn = wri.x + inS * armWristR * 1.18;
    const thumbTipX = wri.x + inS * armWristR * 1.46;
    const thumbTipY = wri.y + handLen * 0.48;
    const thumbWebX = wri.x + inS * armWristR * 0.70;
    const thumbWebY = wri.y + handLen * 0.54;
    const fingerTipX = wri.x + inS * armWristR * 0.14;
    const fingerTipY = wri.y + handLen;

    return [
      `M ${round1(shInnerX)} ${round1(shMidY + 12)}`,
      // Smooth rounded deltoid cap tangent to trapezius slope
      `C ${round1(shInnerX)} ${round1(shTopY + 4)} ${round1(deltoidApexX)} ${round1(shTopY - 2)} ${round1(shOuterX)} ${round1(shMidY)}`,
      // Outer deltoid -> bicep -> elbow
      `C ${round1(bicepOuterX)} ${round1(bicepY - 12)} ${round1(bicepOuterX)} ${round1(bicepY + 16)} ${round1(elbOuterX)} ${round1(elb.y)}`,
      // Outer elbow -> sculpted forearm -> wrist
      `C ${round1(forearmOuterX)} ${round1(forearmY - 8)} ${round1(forearmOuterX)} ${round1(forearmY + 24)} ${round1(wriOuterX)} ${round1(wri.y)}`,
      // Outer hand -> tapered fingers
      `C ${round1(palmOut * 1.01)} ${round1(wri.y + handLen * 0.24)} ${round1(palmOut)} ${round1(wri.y + handLen * 0.54)} ${round1(wri.x + outS * armWristR * 0.52)} ${round1(wri.y + handLen * 0.89)}`,
      `Q ${round1(wri.x + outS * armWristR * 0.16)} ${round1(fingerTipY + 2)} ${round1(fingerTipX)} ${round1(fingerTipY)}`,
      // Inner fingers -> thumb web -> sculpted inner thumb -> inner wrist
      `C ${round1(wri.x + inS * armWristR * 0.52)} ${round1(wri.y + handLen * 0.94)} ${round1(thumbWebX)} ${round1(wri.y + handLen * 0.72)} ${round1(thumbWebX)} ${round1(thumbWebY)}`,
      `Q ${round1(wri.x + inS * armWristR * 1.04)} ${round1(wri.y + handLen * 0.59)} ${round1(thumbTipX)} ${round1(thumbTipY)}`,
      `C ${round1(wri.x + inS * armWristR * 1.54)} ${round1(wri.y + handLen * 0.34)} ${round1(palmIn)} ${round1(wri.y + handLen * 0.18)} ${round1(wriInnerX)} ${round1(wri.y)}`,
      // Inner wrist -> inner forearm -> inner elbow -> inner bicep -> axilla
      `C ${round1(forearmInnerX)} ${round1(forearmY + 22)} ${round1(forearmInnerX)} ${round1(forearmY - 6)} ${round1(elbInnerX)} ${round1(elb.y)}`,
      `C ${round1(bicepInnerX)} ${round1(bicepY + 14)} ${round1(shInnerX + outS * 2)} ${round1(shMidY + 24)} ${round1(shInnerX)} ${round1(shMidY + 12)}`,
      `Z`,
    ].join(' ');
  };

  // Anatomically sculpted cranial/cheekbone/jawline head oval (NO featureless narrow jellybean!)
  const templeY = crown.y + headH * 0.36;
  const cheekY = crown.y + headH * 0.64;
  const jawY = chin.y - headH * 0.14;
  const headPath = [
    `M ${round1(crown.x)} ${round1(crown.y)}`,
    // Right cranial dome to temple
    `C ${round1(crown.x + headRx * 0.64)} ${round1(crown.y)} ${round1(crown.x + headRx * 1.04)} ${round1(crown.y + headH * 0.14)} ${round1(crown.x + headRx)} ${round1(templeY)}`,
    // Right temple to cheekbone & jawline
    `C ${round1(crown.x + headRx * 0.98)} ${round1(cheekY)} ${round1(crown.x + headRx * 0.80)} ${round1(jawY - 4)} ${round1(chin.x + headRx * 0.44)} ${round1(jawY + 4)}`,
    // Smooth sculpted chin
    `C ${round1(chin.x + headRx * 0.24)} ${round1(chin.y)} ${round1(chin.x + headRx * 0.12)} ${round1(chin.y + 3)} ${round1(chin.x)} ${round1(chin.y + 3)}`,
    `C ${round1(chin.x - headRx * 0.12)} ${round1(chin.y + 3)} ${round1(chin.x - headRx * 0.24)} ${round1(chin.y)} ${round1(chin.x - headRx * 0.44)} ${round1(jawY + 4)}`,
    // Left jawline to cheekbone & temple
    `C ${round1(crown.x - headRx * 0.80)} ${round1(jawY - 4)} ${round1(crown.x - headRx * 0.98)} ${round1(cheekY)} ${round1(crown.x - headRx)} ${round1(templeY)}`,
    // Left temple back to crown
    `C ${round1(crown.x - headRx * 1.04)} ${round1(crown.y + headH * 0.14)} ${round1(crown.x - headRx * 0.64)} ${round1(crown.y)} ${round1(crown.x)} ${round1(crown.y)}`,
    `Z`,
  ].join(' ');

  const leftArmPath = showFullArms ? buildSculptedArmPath(lSh, lElb, lWri, -1) : '';
  const rightArmPath = showFullArms ? buildSculptedArmPath(rSh, rElb, rWri, 1) : '';

  // User-space horizontal studio lighting bounds so body & arms share bit-identical base gradient (ZERO joint seams!)
  const figHalfSpan = Math.max(shoulderSpan * 0.72, (rHip.x - lHip.x) * 0.65, W * 0.18);
  const gradX1 = round1(torsoCx - figHalfSpan);
  const gradX2 = round1(torsoCx + figHalfSpan);

  // Sculptural anatomy shading landmarks
  const clavY = lerp(neckBase.y, (lSh.y + rSh.y) / 2, 0.56);
  const clavLeftX = lerp(neckBase.x - neckHalfW, lSh.x, 0.62);
  const clavRightX = lerp(neckBase.x + neckHalfW, rSh.x, 0.62);
  const bustY = chestC.y + (isFemale ? 6 : 2);
  const bustRx = chestHalfW * (isFemale ? 0.36 : 0.42);
  const bustRy = figH * (isFemale ? 0.032 : 0.025);
  const bustOffX = chestHalfW * 0.42;

  return `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">
  <defs>
    <radialGradient id="studioGlow" cx="48%" cy="38%" r="64%">
      <stop offset="0%" stop-color="#FAF8F5"/>
      <stop offset="56%" stop-color="#F1EEE8"/>
      <stop offset="100%" stop-color="#E5E0D7"/>
    </radialGradient>
    <linearGradient id="floorBand" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#DDD7CD" stop-opacity="0"/>
      <stop offset="35%" stop-color="#D9D3C8" stop-opacity="0.45"/>
      <stop offset="100%" stop-color="#CFC8BC" stop-opacity="0.72"/>
    </linearGradient>
    <!-- Unified user-space cylindrical 3D key-light studio skin shading (subtle balanced tone across both legs!) -->
    <linearGradient id="skinUnified" gradientUnits="userSpaceOnUse" x1="${gradX1}" y1="0" x2="${gradX2}" y2="0">
      <stop offset="0%" stop-color="${palette.shadow}"/>
      <stop offset="16%" stop-color="${palette.base}"/>
      <stop offset="38%" stop-color="${palette.highlight}"/>
      <stop offset="60%" stop-color="${palette.base}"/>
      <stop offset="86%" stop-color="${palette.shadow}"/>
      <stop offset="96%" stop-color="${palette.midShadow}"/>
      <stop offset="100%" stop-color="${palette.rimLight}"/>
    </linearGradient>
    <linearGradient id="skinTorsoDepth" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="${palette.deepShadow}" stop-opacity="0.18"/>
      <stop offset="16%" stop-color="${palette.shadow}" stop-opacity="0.03"/>
      <stop offset="40%" stop-color="${palette.specHighlight}" stop-opacity="0.16"/>
      <stop offset="60%" stop-color="${palette.base}" stop-opacity="0"/>
      <stop offset="86%" stop-color="${palette.deepShadow}" stop-opacity="0.16"/>
      <stop offset="97%" stop-color="${palette.rimLight}" stop-opacity="0.20"/>
      <stop offset="100%" stop-color="${palette.shadow}" stop-opacity="0.14"/>
    </linearGradient>
    <linearGradient id="limbCylinder" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="${palette.deepShadow}" stop-opacity="0.16"/>
      <stop offset="34%" stop-color="${palette.specHighlight}" stop-opacity="0.18"/>
      <stop offset="66%" stop-color="${palette.base}" stop-opacity="0"/>
      <stop offset="100%" stop-color="${palette.deepShadow}" stop-opacity="0.18"/>
    </linearGradient>
    <linearGradient id="armShadeFade" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#FFFFFF" stop-opacity="0"/>
      <stop offset="22%" stop-color="#FFFFFF" stop-opacity="1"/>
      <stop offset="100%" stop-color="#FFFFFF" stop-opacity="1"/>
    </linearGradient>
    <mask id="armShadeMask">
      <rect x="0" y="${round1(Math.min(lSh.y, rSh.y))}" width="${W}" height="${round1(H - Math.min(lSh.y, rSh.y))}" fill="url(#armShadeFade)"/>
    </mask>
    <radialGradient id="headSphere" cx="38%" cy="34%" r="68%">
      <stop offset="0%" stop-color="${palette.specHighlight}"/>
      <stop offset="32%" stop-color="${palette.highlight}"/>
      <stop offset="68%" stop-color="${palette.base}"/>
      <stop offset="92%" stop-color="${palette.shadow}"/>
      <stop offset="100%" stop-color="${palette.rimLight}"/>
    </radialGradient>
    <radialGradient id="chinCastShadow" cx="50%" cy="22%" r="65%">
      <stop offset="0%" stop-color="${palette.deepShadow}" stop-opacity="0.46"/>
      <stop offset="60%" stop-color="${palette.shadow}" stop-opacity="0.18"/>
      <stop offset="100%" stop-color="${palette.shadow}" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="softFormHighlight" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="${palette.specHighlight}" stop-opacity="0.26"/>
      <stop offset="100%" stop-color="${palette.specHighlight}" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="softFormShadow" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="${palette.deepShadow}" stop-opacity="0.22"/>
      <stop offset="100%" stop-color="${palette.deepShadow}" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="floorShadowWide" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#1E1A16" stop-opacity="0.22"/>
      <stop offset="58%" stop-color="#1E1A16" stop-opacity="0.09"/>
      <stop offset="100%" stop-color="#1E1A16" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="footContactShadow" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#1A1612" stop-opacity="0.34"/>
      <stop offset="70%" stop-color="#1A1612" stop-opacity="0.12"/>
      <stop offset="100%" stop-color="#1A1612" stop-opacity="0"/>
    </radialGradient>
    <clipPath id="bodyClip">
      <path d="${unifiedBodyPath}"/>
    </clipPath>
    <clipPath id="headClip">
      <path d="${headPath}"/>
    </clipPath>
    ${showFullArms ? `<clipPath id="leftArmClip"><path d="${leftArmPath}"/></clipPath><clipPath id="rightArmClip"><path d="${rightArmPath}"/></clipPath>` : ''}
  </defs>

  <!-- Studio Cyclorama Backdrop -->
  <rect width="${W}" height="${H}" fill="url(#studioGlow)"/>
  <rect x="0" y="${round1(footFloorY - 28)}" width="${W}" height="${round1(H - footFloorY + 28)}" fill="url(#floorBand)"/>

  <!-- Grounded Studio Floor & Individual Foot Contact Shadows -->
  <ellipse cx="${round1(torsoCx)}" cy="${round1(footFloorY + 3)}" rx="${round1(Math.max(82, shoulderSpan * 0.64))}" ry="${round1(clamp(H * 0.015, 8, 18))}" fill="url(#floorShadowWide)"/>
  <ellipse cx="${round1(lFoot.x - ankleHalfW * 0.15)}" cy="${round1(lFoot.y + 1.5)}" rx="${round1(ankleHalfW * 1.75)}" ry="${round1(clamp(H * 0.006, 3, 7))}" fill="url(#footContactShadow)"/>
  <ellipse cx="${round1(rFoot.x + ankleHalfW * 0.15)}" cy="${round1(rFoot.y + 1.5)}" rx="${round1(ankleHalfW * 1.75)}" ry="${round1(clamp(H * 0.006, 3, 7))}" fill="url(#footContactShadow)"/>

  <!-- Base Unified Mannequin Silhouette (Zero Joint Seams!) -->
  <g stroke="none">
    ${showFullArms ? `<path d="${leftArmPath}" fill="url(#skinUnified)"/>` : ''}
    ${showFullArms ? `<path d="${rightArmPath}" fill="url(#skinUnified)"/>` : ''}
    <path d="${unifiedBodyPath}" fill="url(#skinUnified)"/>
  </g>

  <!-- Volumetric 3D Arm Form Shading (smoothly faded from shoulder socket — zero hard band!) -->
  ${
    showFullArms
      ? `<g clip-path="url(#leftArmClip)" mask="url(#armShadeMask)"><rect x="${round1(Math.min(lSh.x, lWri.x) - armUpperR * 2)}" y="${round1(lSh.y)}" width="${round1(armUpperR * 4.5)}" height="${round1(lWri.y - lSh.y + figH * 0.14)}" fill="url(#limbCylinder)"/></g>
  <g clip-path="url(#rightArmClip)" mask="url(#armShadeMask)"><rect x="${round1(Math.min(rSh.x, rWri.x) - armUpperR * 2)}" y="${round1(rSh.y)}" width="${round1(armUpperR * 4.5)}" height="${round1(rWri.y - rSh.y + figH * 0.14)}" fill="url(#limbCylinder)"/></g>`
      : ''
  }

  <!-- Volumetric 3D Torso, Clavicle, Chest, Pelvis & Leg Sculpting (Clipped Strictly to Silhouette) -->
  <g clip-path="url(#bodyClip)">
    <rect x="${round1(torsoCx - figHalfSpan)}" y="${round1(neckTopY)}" width="${round1(figHalfSpan * 2)}" height="${round1(footFloorY - neckTopY + 8)}" fill="url(#skinTorsoDepth)"/>
    <!-- Under-chin cast shadow onto upper neck -->
    <ellipse cx="${round1(chin.x + 2)}" cy="${round1(chin.y + 6)}" rx="${round1(neckHalfW * 1.25)}" ry="${round1(headH * 0.17)}" fill="url(#chinCastShadow)"/>
    <!-- Suprasternal notch & subtle collarbone sculpting -->
    <ellipse cx="${round1(neckBase.x)}" cy="${round1(clavY + 5)}" rx="${round1(neckHalfW * 0.55)}" ry="${round1(figH * 0.009)}" fill="url(#softFormShadow)"/>
    <path d="M ${round1(clavLeftX)} ${round1(clavY)} Q ${round1(lerp(clavLeftX, neckBase.x, 0.55))} ${round1(clavY + 6)} ${round1(neckBase.x - 5)} ${round1(clavY + 4)}" fill="none" stroke="${palette.specHighlight}" stroke-opacity="0.34" stroke-width="2.6" stroke-linecap="round"/>
    <path d="M ${round1(clavRightX)} ${round1(clavY)} Q ${round1(lerp(clavRightX, neckBase.x, 0.55))} ${round1(clavY + 6)} ${round1(neckBase.x + 5)} ${round1(clavY + 4)}" fill="none" stroke="${palette.specHighlight}" stroke-opacity="0.28" stroke-width="2.4" stroke-linecap="round"/>
    <path d="M ${round1(clavLeftX + 6)} ${round1(clavY + 4)} Q ${round1(neckBase.x)} ${round1(clavY + 12)} ${round1(clavRightX - 6)} ${round1(clavY + 4)}" fill="none" stroke="${palette.shadow}" stroke-opacity="0.16" stroke-width="1.6" stroke-linecap="round"/>
    <!-- Subtle chest / bust / pectoral sculptural volume -->
    <ellipse cx="${round1(torsoCx - bustOffX)}" cy="${round1(bustY - 4)}" rx="${round1(bustRx)}" ry="${round1(bustRy)}" fill="url(#softFormHighlight)"/>
    <ellipse cx="${round1(torsoCx + bustOffX)}" cy="${round1(bustY - 4)}" rx="${round1(bustRx * 0.92)}" ry="${round1(bustRy * 0.92)}" fill="url(#softFormHighlight)" opacity="0.72"/>
    <ellipse cx="${round1(torsoCx - bustOffX * 0.95)}" cy="${round1(bustY + bustRy * 0.78)}" rx="${round1(bustRx * 0.95)}" ry="${round1(bustRy * 0.52)}" fill="url(#softFormShadow)" opacity="${isFemale ? '0.68' : isMale ? '0.52' : '0.42'}"/>
    <ellipse cx="${round1(torsoCx + bustOffX * 0.95)}" cy="${round1(bustY + bustRy * 0.78)}" rx="${round1(bustRx * 0.95)}" ry="${round1(bustRy * 0.52)}" fill="url(#softFormShadow)" opacity="${isFemale ? '0.78' : isMale ? '0.58' : '0.48'}"/>
    <!-- Subtle midline atelier form highlight & inner-thigh / hip occlusion -->
    <ellipse cx="${round1(torsoCx - chestHalfW * 0.14)}" cy="${round1(lerp(chestC.y, waistY, 0.65))}" rx="${round1(chestHalfW * 0.28)}" ry="${round1((waistY - chestC.y) * 0.75)}" fill="url(#softFormHighlight)" opacity="0.55"/>
    <ellipse cx="${round1(pelvis.x)}" cy="${round1(crotchY + 4)}" rx="${round1((rHip.x - lHip.x) * 0.24)}" ry="${round1(figH * 0.036)}" fill="url(#softFormShadow)" opacity="0.75"/>
    <!-- Subtle front-thigh & knee cylindrical highlights -->
    <ellipse cx="${round1(lKnee.x - kneeHalfW * 0.18)}" cy="${round1(lerp(hipY, lKnee.y, 0.55))}" rx="${round1(kneeHalfW * 0.55)}" ry="${round1((lKnee.y - hipY) * 0.38)}" fill="url(#softFormHighlight)" opacity="0.65"/>
    <ellipse cx="${round1(rKnee.x - kneeHalfW * 0.18)}" cy="${round1(lerp(hipY, rKnee.y, 0.55))}" rx="${round1(kneeHalfW * 0.55)}" ry="${round1((rKnee.y - hipY) * 0.38)}" fill="url(#softFormHighlight)" opacity="0.52"/>
    <ellipse cx="${round1(lKnee.x - kneeHalfW * 0.12)}" cy="${round1(lKnee.y - 2)}" rx="${round1(kneeHalfW * 0.42)}" ry="${round1(figH * 0.015)}" fill="url(#softFormHighlight)" opacity="0.62"/>
    <ellipse cx="${round1(rKnee.x - kneeHalfW * 0.12)}" cy="${round1(rKnee.y - 2)}" rx="${round1(kneeHalfW * 0.42)}" ry="${round1(figH * 0.015)}" fill="url(#softFormHighlight)" opacity="0.52"/>
    <ellipse cx="${round1(lKnee.x + 2)}" cy="${round1(lKnee.y + figH * 0.014)}" rx="${round1(kneeHalfW * 0.52)}" ry="${round1(figH * 0.009)}" fill="url(#softFormShadow)" opacity="0.48"/>
    <ellipse cx="${round1(rKnee.x + 2)}" cy="${round1(rKnee.y + figH * 0.014)}" rx="${round1(kneeHalfW * 0.52)}" ry="${round1(figH * 0.009)}" fill="url(#softFormShadow)" opacity="0.48"/>
    <!-- Subtle axillary fold shadows when full arms are visible -->
    ${
      showFullArms
        ? `<path d="M ${round1(lChestX + 2)} ${round1(axillaY - 6)} Q ${round1(lChestX - 2)} ${round1(axillaY + 8)} ${round1(lChestX + 4)} ${round1(axillaY + 20)}" fill="none" stroke="${palette.deepShadow}" stroke-opacity="0.20" stroke-width="2.2" stroke-linecap="round"/>
    <path d="M ${round1(rChestX - 2)} ${round1(axillaY - 6)} Q ${round1(rChestX + 2)} ${round1(axillaY + 8)} ${round1(rChestX - 4)} ${round1(axillaY + 20)}" fill="none" stroke="${palette.deepShadow}" stroke-opacity="0.22" stroke-width="2.2" stroke-linecap="round"/>`
        : ''
    }
  </g>

  <!-- Sculpted Cranial/Jawline Mannequin Head -->
  <path d="${headPath}" fill="url(#headSphere)"/>
  <g clip-path="url(#headClip)">
    <ellipse cx="${round1(crown.x - headRx * 0.24)}" cy="${round1(crown.y + headH * 0.34)}" rx="${round1(headRx * 0.52)}" ry="${round1(headH * 0.28)}" fill="url(#softFormHighlight)" opacity="0.68"/>
    <ellipse cx="${round1(crown.x + headRx * 0.62)}" cy="${round1(chin.y - headH * 0.28)}" rx="${round1(headRx * 0.55)}" ry="${round1(headH * 0.38)}" fill="url(#softFormShadow)" opacity="0.62"/>
  </g>
</svg>`;
}

/**
 * Render sculpted mannequin wrists & hands emerging cleanly from long-sleeve garment cuffs.
 * Composited directly BEHIND the sleeved garment so real garment cuffs overlap the wrist naturally.
 */
function renderCuffHandsSvg(spec, width, height, cuffHands) {
  const a = computeMannequinAnatomy(spec, width, height);
  const { palette, figH } = a;
  const baseHandLen = clamp(figH * 0.084, 46, 78);

  const handElements = cuffHands
    .map((h, idx) => {
      const sideSign = h.side === 'left' ? -1 : 1;
      const wristR = clamp(h.cuffWidth * 0.29, a.armWristR * 0.85, a.armWristR * 1.25);
      const handLen = clamp(baseHandLen * clamp(wristR / Math.max(8, a.armWristR), 0.88, 1.12), 44, 82);
      const cuffTuck = Math.max(10, Math.round(wristR * 1.15));
      const localPath = buildSculptedHandLocalPath(wristR, handLen, sideSign, cuffTuck);
      const angle = clamp(h.angleDeg || 0, -28, 28);
      return `<g transform="translate(${round1(h.x)}, ${round1(h.y)}) rotate(${round1(angle)})">
      <defs>
        <clipPath id="chClip${idx}"><path d="${localPath}"/></clipPath>
      </defs>
      <path d="${localPath}" fill="url(#handSkin)"/>
      <g clip-path="url(#chClip${idx})">
        <!-- Soft sleeve-cuff ambient occlusion shadow on emerging wrist -->
        <rect x="${round1(-wristR * 2)}" y="${round1(-cuffTuck)}" width="${round1(wristR * 4)}" height="${round1(cuffTuck + wristR * 1.3)}" fill="url(#cuffAo)"/>
      </g>
    </g>`;
    })
    .join('\n');

  return `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">
  <defs>
    <linearGradient id="handSkin" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="${palette.shadow}"/>
      <stop offset="32%" stop-color="${palette.highlight}"/>
      <stop offset="68%" stop-color="${palette.base}"/>
      <stop offset="100%" stop-color="${palette.shadow}"/>
    </linearGradient>
    <linearGradient id="cuffAo" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="${palette.deepShadow}" stop-opacity="0.58"/>
      <stop offset="55%" stop-color="${palette.deepShadow}" stop-opacity="0.28"/>
      <stop offset="100%" stop-color="${palette.deepShadow}" stop-opacity="0"/>
    </linearGradient>
  </defs>
  ${handElements}
</svg>`;
}

async function getOrRenderMannequinBase(spec, width, height, renderOpts = {}) {
  const tr = renderOpts?.trouserLegs;
  const trKey = tr
    ? `:tr=${Math.round(tr.leftCenterX)},${Math.round(tr.rightCenterX)},${Math.round(tr.halfW)},${Math.round(tr.hemLeftCenterX || tr.leftCenterX)},${Math.round(tr.hemRightCenterX || tr.rightCenterX)}`
    : '';
  const ue = renderOpts?.upperBodyEnvelope;
  const ueKey = ue
    ? `:ue=${Math.round(ue.shoulderTopY)},${Math.round(ue.innerLeftX)},${Math.round(ue.innerRightX)}`
    : '';
  const armKey = `:am=${renderOpts?.armMode || 'full'}`;
  const ssg = renderOpts?.shortSleeveGuide;
  const ssgKey = ssg ? `:ssg=${Math.round(ssg.leftX)},${Math.round(ssg.rightX)}` : '';

  const specDigest = crypto
    .createHash('sha256')
    .update(
      JSON.stringify({
        id: spec?.id || 'default',
        derivedAt: spec?.derivedAt || '',
        genderPresentation: spec?.genderPresentation || 'neutral',
        bodyType: spec?.bodyType || 'average',
        pose: spec?.pose || null,
        proportions: spec?.proportions || null,
        landmarks: spec?.landmarks || null,
        appearance: spec?.appearance || null,
      })
    )
    .digest('hex')
    .slice(0, 24);
  const key = `${specDigest}:${width}x${height}${armKey}${trKey}${ueKey}${ssgKey}`;
  const cached = lruGet(mannequinBaseCache, key);
  if (cached) {
    return { buffer: cached, cacheHit: true };
  }
  if (inFlightMannequinBase.has(key)) {
    const buf = await inFlightMannequinBase.get(key);
    return { buffer: buf, cacheHit: true };
  }
  const promise = (async () => {
    const svg = renderMannequinSvg(spec, width, height, renderOpts);
    const pngBuf = await sharp(Buffer.from(svg)).png({ compressionLevel: 4 }).toBuffer();
    lruSet(mannequinBaseCache, key, pngBuf, MANNEQUIN_BASE_CACHE_MAX);
    return pngBuf;
  })();
  inFlightMannequinBase.set(key, promise);
  try {
    const pngBuf = await promise;
    return { buffer: pngBuf, cacheHit: false };
  } finally {
    inFlightMannequinBase.delete(key);
  }
}

// ─── Garment Cutout, Studio Matting, Decontamination & Geometry Metrics ──────

function isSkinPixel(r, g, b) {
  const y = 0.299 * r + 0.587 * g + 0.114 * b;
  const cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
  const cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;
  return y > 55 && cb >= 77 && cb <= 127 && cr >= 133 && cr <= 175 && r > g && r > b;
}

/**
 * Estimate both global median studio background AND smooth per-row left/right background
 * colors so subtle gradient studio lighting (e.g. MrPorter off-white studio backdrops)
 * is cleanly subtracted without leaving edge halos.
 */
function estimateBorderBackgroundModel(rgba, W, H) {
  const rs = [];
  const gs = [];
  const bs = [];
  const patch = Math.max(2, Math.min(8, Math.floor(Math.min(W, H) * 0.045)));

  const sampleInto = (x, y, arrR, arrG, arrB) => {
    const idx = (y * W + x) * 4;
    if (rgba[idx + 3] < 32) return;
    arrR.push(rgba[idx]);
    arrG.push(rgba[idx + 1]);
    arrB.push(rgba[idx + 2]);
  };

  for (let y = 0; y < patch; y++) {
    for (let x = 0; x < patch; x++) {
      sampleInto(x, y, rs, gs, bs);
      sampleInto(W - 1 - x, y, rs, gs, bs);
      sampleInto(x, H - 1 - y, rs, gs, bs);
      sampleInto(W - 1 - x, H - 1 - y, rs, gs, bs);
    }
  }
  for (let x = Math.floor(W * 0.12); x < Math.floor(W * 0.88); x += Math.max(1, Math.floor(W / 24))) {
    sampleInto(x, 0, rs, gs, bs);
    sampleInto(x, H - 1, rs, gs, bs);
  }
  for (let y = Math.floor(H * 0.12); y < Math.floor(H * 0.88); y += Math.max(1, Math.floor(H / 24))) {
    sampleInto(0, y, rs, gs, bs);
    sampleInto(W - 1, y, rs, gs, bs);
  }

  let medR = 255;
  let medG = 255;
  let medB = 255;
  let std = 2;
  if (rs.length > 0) {
    rs.sort((a, b) => a - b);
    gs.sort((a, b) => a - b);
    bs.sort((a, b) => a - b);
    const mid = Math.floor(rs.length / 2);
    medR = rs[mid];
    medG = gs[mid];
    medB = bs[mid];
    let varSum = 0;
    for (let i = 0; i < rs.length; i++) {
      varSum += Math.abs(rs[i] - medR) + Math.abs(gs[i] - medG) + Math.abs(bs[i] - medB);
    }
    std = varSum / Math.max(1, rs.length * 3);
  }

  // Per-row left/right border model (clamped close to global median so garments touching an edge never corrupt it)
  const leftBgR = new Float32Array(H);
  const leftBgG = new Float32Array(H);
  const leftBgB = new Float32Array(H);
  const rightBgR = new Float32Array(H);
  const rightBgG = new Float32Array(H);
  const rightBgB = new Float32Array(H);

  for (let y = 0; y < H; y++) {
    const lIdx = (y * W + Math.min(2, W - 1)) * 4;
    const rIdx = (y * W + Math.max(0, W - 3)) * 4;
    const lDist = Math.hypot(rgba[lIdx] - medR, rgba[lIdx + 1] - medG, rgba[lIdx + 2] - medB);
    const rDist = Math.hypot(rgba[rIdx] - medR, rgba[rIdx + 1] - medG, rgba[rIdx + 2] - medB);
    if (lDist <= 28) {
      leftBgR[y] = rgba[lIdx];
      leftBgG[y] = rgba[lIdx + 1];
      leftBgB[y] = rgba[lIdx + 2];
    } else {
      leftBgR[y] = medR;
      leftBgG[y] = medG;
      leftBgB[y] = medB;
    }
    if (rDist <= 28) {
      rightBgR[y] = rgba[rIdx];
      rightBgG[y] = rgba[rIdx + 1];
      rightBgB[y] = rgba[rIdx + 2];
    } else {
      rightBgR[y] = medR;
      rightBgG[y] = medG;
      rightBgB[y] = medB;
    }
  }

  return {
    r: medR,
    g: medG,
    b: medB,
    std,
    luma: 0.299 * medR + 0.587 * medG + 0.114 * medB,
    chroma: Math.max(medR, medG, medB) - Math.min(medR, medG, medB),
    leftBgR,
    leftBgG,
    leftBgB,
    rightBgR,
    rightBgG,
    rightBgB,
  };
}

/**
 * Clean studio background removal:
 *   1. Spatial local-background border flood-fill WITHOUT 2px lookahead halo barrier.
 *   2. Neutral studio drop-shadow sweep for high-contrast/dark garments.
 *   3. Enclosed interior background pocket removal (armpits, inner-legs) while protecting
 *      centered buttons, zippers, and neck brand tags.
 */
function removeStudioBackground(rgba, W, H, slot = 'top') {
  const N = W * H;
  const bg = estimateBorderBackgroundModel(rgba, W, H);
  const distToBg = new Float32Array(N);
  const luma = new Float32Array(N);
  const chroma = new Float32Array(N);
  const fgLumas = [];
  let highContrastCount = 0;

  for (let y = 0; y < H; y++) {
    const lR = bg.leftBgR[y];
    const lG = bg.leftBgG[y];
    const lB = bg.leftBgB[y];
    const rR = bg.rightBgR[y];
    const rG = bg.rightBgG[y];
    const rB = bg.rightBgB[y];
    const invW = 1 / Math.max(1, W - 1);
    const rowOff = y * W;
    for (let x = 0; x < W; x++) {
      const i = rowOff + x;
      const t = x * invW;
      const bR = lR + (rR - lR) * t;
      const bG = lG + (rG - lG) * t;
      const bB = lB + (rB - lB) * t;
      const r = rgba[i * 4];
      const g = rgba[i * 4 + 1];
      const b = rgba[i * 4 + 2];
      const d = Math.hypot(r - bR, g - bG, b - bB);
      const l = 0.299 * r + 0.587 * g + 0.114 * b;
      const ch = Math.max(r, g, b) - Math.min(r, g, b);
      distToBg[i] = d;
      luma[i] = l;
      chroma[i] = ch;
      if (d > 40 || ch > 26) {
        highContrastCount++;
        if ((i & 3) === 0 && d > 36) fgLumas.push(l);
      }
    }
  }

  const hasHighContrastFg = highContrastCount / Math.max(1, N) >= 0.065;
  const isWhiteOnWhite = bg.luma > 195 && !hasHighContrastFg;

  fgLumas.sort((a, b) => a - b);
  const fgMedianLuma = fgLumas.length > 0 ? fgLumas[Math.floor(fgLumas.length * 0.5)] : bg.luma;
  const isLightGarment = isWhiteOnWhite || (fgMedianLuma > 212 && bg.luma > 185);
  const isDarkGarment = !isWhiteOnWhite && fgMedianLuma < 118 && bg.luma > 200;
  const isMediumGarment = !isWhiteOnWhite && !isDarkGarment && !isLightGarment && fgMedianLuma < 198 && bg.luma > 200;

  const bgTol = isWhiteOnWhite
    ? bg.std < 1.3
      ? clamp(4.2 + bg.std * 1.1, 4.2, 6.8)
      : clamp(7.8 + bg.std * 1.1, 7.8, 12.0)
    : isDarkGarment
      ? clamp(30 + bg.std * 1.5, 30, 46)
      : clamp(22 + bg.std * 1.4, 22, 34);

  const bgWarmth = bg.r - bg.b;

  const isStudioDropShadow = (idx) => {
    if (isWhiteOnWhite) return false;
    const r = rgba[idx * 4];
    const g = rgba[idx * 4 + 1];
    const b = rgba[idx * 4 + 2];
    const warmthDiff = Math.abs((r - b) - bgWarmth);
    if (isDarkGarment) {
      // Soft neutral light-grey cast shadow next to dark navy/black garments (e.g. MrPorter drop shadow)
      return luma[idx] >= Math.max(162, bg.luma - 78) && chroma[idx] <= Math.max(20, bg.chroma + 14) && warmthDiff <= 18;
    }
    if (isMediumGarment) {
      // Conservative neutral shadow sweep — never eats warm beige/camel/colored fabric
      return (
        luma[idx] >= Math.max(198, bg.luma - 36) &&
        distToBg[idx] <= 46 &&
        chroma[idx] <= Math.max(12, bg.chroma + 7) &&
        warmthDiff <= 9 &&
        luma[idx] - fgMedianLuma >= 34
      );
    }
    return false;
  };

  const runBorderFloodfill = (tol, stepLimit, barrier2Px) => {
    const visited = new Uint8Array(N);
    const queue = new Int32Array(N);
    let qHead = 0;
    let qTail = 0;

    const seed = (idx) => {
      if (!visited[idx] && (distToBg[idx] <= tol * 1.15 || isStudioDropShadow(idx))) {
        visited[idx] = 1;
        queue[qTail++] = idx;
      }
    };
    for (let x = 0; x < W; x++) {
      seed(x);
      seed((H - 1) * W + x);
    }
    for (let y = 0; y < H; y++) {
      seed(y * W);
      seed(y * W + W - 1);
    }

    while (qHead < qTail) {
      const p = queue[qHead++];
      const x = p % W;
      const y = (p - x) / W;

      const tryNeighbor = (nIdx, nx, ny) => {
        if (visited[nIdx]) return;
        if (isWhiteOnWhite) {
          const edgeStep = Math.abs(luma[nIdx] - luma[p]);
          let grad2 = 0;
          if (nx >= 2 && nx < W - 2 && ny >= 2 && ny < H - 2) {
            grad2 = Math.abs(luma[nIdx + 2] - luma[nIdx - 2]) + Math.abs(luma[nIdx + 2 * W] - luma[nIdx - 2 * W]);
          }
          if (distToBg[nIdx] <= tol && edgeStep < stepLimit && grad2 < barrier2Px) {
            visited[nIdx] = 1;
            queue[qTail++] = nIdx;
          }
        } else if (distToBg[nIdx] <= tol || isStudioDropShadow(nIdx)) {
          visited[nIdx] = 1;
          queue[qTail++] = nIdx;
        }
      };

      if (x > 0) tryNeighbor(p - 1, x - 1, y);
      if (x < W - 1) tryNeighbor(p + 1, x + 1, y);
      if (y > 0) tryNeighbor(p - W, x, y - 1);
      if (y < H - 1) tryNeighbor(p + W, x, y + 1);
    }
    return visited;
  };

  const initStepLimit = isWhiteOnWhite ? (bg.std < 1.3 ? 3.8 : 6.2) : 999;
  const initBarrier2Px = isWhiteOnWhite ? (bg.std < 1.3 ? 6.4 : 11.0) : 999;
  const initTol = isWhiteOnWhite && bg.std < 1.3 ? Math.min(bgTol, 3.6) : bgTol;
  let visited = runBorderFloodfill(initTol, initStepLimit, initBarrier2Px);

  // Safety check for ultra-subtle white-on-white tees/shirts: if floodfill leaked inside the garment
  // leaving < 18% foreground area, retry with tighter edge barrier!
  if (isWhiteOnWhite) {
    let fgCount = 0;
    for (let i = 0; i < N; i++) if (!visited[i]) fgCount++;
    if (fgCount < N * 0.18) {
      visited = runBorderFloodfill(Math.max(2.4, initTol * 0.65), 3.2, 5.4);
    }
  }

  const alpha = new Uint8Array(N);
  for (let i = 0; i < N; i++) {
    alpha[i] = visited[i] ? 0 : 255;
  }

  // For white/light tops/shirts/polos (including bright white garments on light-grey walls where
  // collar fold shadows match studio wall luminance!), seal torso core & collar interior cleanly
  // while keeping outer garment edges and long-sleeve armpit gaps strictly intact!
  if (isLightGarment && ['top', 'layer', 'dress'].includes(slot)) {
    let fgMinX = W;
    let fgMaxX = -1;
    let fgMinY = H;
    let fgMaxY = -1;
    for (let y = 0; y < H; y++) {
      const rowOff = y * W;
      for (let x = 0; x < W; x++) {
        if (alpha[rowOff + x] > 0) {
          if (x < fgMinX) fgMinX = x;
          if (x > fgMaxX) fgMaxX = x;
          if (y < fgMinY) fgMinY = y;
          if (y > fgMaxY) fgMaxY = y;
        }
      }
    }
    if (fgMaxX > fgMinX + 30 && fgMaxY > fgMinY + 40) {
      const fgW = fgMaxX - fgMinX + 1;
      const fgH = fgMaxY - fgMinY + 1;
      // Check if garment has separated long sleeves in lower half (e.g. white long-sleeve linen shirt)
      let separatedLower = 0;
      let lowerRows = 0;
      for (let y = fgMinY + Math.floor(fgH * 0.56); y <= fgMinY + Math.floor(fgH * 0.90); y++) {
        lowerRows++;
        let segs = 0;
        let inSeg = false;
        let segLen = 0;
        const rowOff = y * W;
        for (let x = fgMinX; x <= fgMaxX; x++) {
          if (alpha[rowOff + x] > 0) {
            if (!inSeg) { inSeg = true; segLen = 1; }
            else segLen++;
          } else if (inSeg) {
            inSeg = false;
            if (segLen >= Math.max(6, fgW * 0.06)) segs++;
          }
        }
        if (inSeg && segLen >= Math.max(6, fgW * 0.06)) segs++;
        if (segs >= 3) separatedLower++;
      }
      const hasSeparatedLongSleeves = lowerRows > 0 && separatedLower / lowerRows >= 0.18;

      // 1. Horizontal scanline seal: full-width for short-sleeve/sleeveless convex tops; torso-core [27%..73%] when long sleeves are separated
      const coreMinX = hasSeparatedLongSleeves ? fgMinX + Math.floor(fgW * 0.27) : fgMinX;
      const coreMaxX = hasSeparatedLongSleeves ? fgMinX + Math.floor(fgW * 0.73) : fgMaxX;
      const collarEndY = fgMinY + Math.floor(fgH * 0.28);
      for (let y = fgMinY + 1; y <= fgMaxY; y++) {
        const bandL = y <= collarEndY ? (hasSeparatedLongSleeves ? fgMinX + Math.floor(fgW * 0.22) : fgMinX) : coreMinX;
        const bandR = y <= collarEndY ? (hasSeparatedLongSleeves ? fgMinX + Math.floor(fgW * 0.78) : fgMaxX) : coreMaxX;
        let firstOn = -1;
        let lastOn = -1;
        const rowOff = y * W;
        for (let x = bandL; x <= bandR; x++) {
          if (alpha[rowOff + x] > 0) {
            if (firstOn < 0) firstOn = x;
            lastOn = x;
          }
        }
        if (firstOn >= 0 && lastOn - firstOn >= 10) {
          for (let x = firstOn; x <= lastOn; x++) alpha[rowOff + x] = 255;
        }
      }
      // 2. Vertical column seal inside inner torso + outer sleeves (closes any small white-on-white sleeve shadow notches!)
      const vMinX = hasSeparatedLongSleeves ? fgMinX + Math.floor(fgW * 0.30) : fgMinX + 2;
      const vMaxX = hasSeparatedLongSleeves ? fgMinX + Math.floor(fgW * 0.70) : fgMaxX - 2;
      for (let x = vMinX; x <= vMaxX; x++) {
        let firstY = -1;
        let lastY = -1;
        for (let y = fgMinY; y <= fgMaxY; y++) {
          if (alpha[y * W + x] > 0) {
            if (firstY < 0) firstY = y;
            lastY = y;
          }
        }
        const minSpan = hasSeparatedLongSleeves ? Math.floor(fgH * 0.35) : Math.floor(fgH * 0.08);
        if (firstY >= 0 && lastY - firstY >= minSpan) {
          for (let y = firstY; y <= lastY; y++) alpha[y * W + x] = 255;
        }
      }
    }
  }

  // Enclosed interior background pocket cleanup (e.g. armpit triangles between sleeves and waist,
  // or enclosed space between trouser legs) while protecting centered buttons/zippers/neck tags.
  if (!isLightGarment) {
    let fgMinX = W;
    let fgMaxX = -1;
    let fgMinY = H;
    let fgMaxY = -1;
    for (let y = 0; y < H; y++) {
      const rowOff = y * W;
      for (let x = 0; x < W; x++) {
        if (alpha[rowOff + x] > 0) {
          if (x < fgMinX) fgMinX = x;
          if (x > fgMaxX) fgMaxX = x;
          if (y < fgMinY) fgMinY = y;
          if (y > fgMaxY) fgMaxY = y;
        }
      }
    }
    const fgW = Math.max(1, fgMaxX - fgMinX + 1);
    const fgH = Math.max(1, fgMaxY - fgMinY + 1);
    const fgCx = fgMinX + fgW * 0.5;

    const interiorTol = isDarkGarment ? Math.max(26, bgTol * 0.9) : Math.max(15, bgTol * 0.72);
    const isInteriorBgCandidate = (idx) => {
      if (alpha[idx] === 0) return false;
      return distToBg[idx] <= interiorTol || (isDarkGarment && isStudioDropShadow(idx));
    };

    const pocketVisited = new Uint8Array(N);
    const compPixels = new Int32Array(N);

    for (let i = 0; i < N; i++) {
      if (pocketVisited[i] || !isInteriorBgCandidate(i)) continue;
      let head = 0;
      let tail = 0;
      pocketVisited[i] = 1;
      compPixels[tail++] = i;
      let sumX = 0;
      let sumY = 0;
      while (head < tail) {
        const p = compPixels[head++];
        const px = p % W;
        const py = (p - px) / W;
        sumX += px;
        sumY += py;
        if (px > 0 && !pocketVisited[p - 1] && isInteriorBgCandidate(p - 1)) {
          pocketVisited[p - 1] = 1;
          compPixels[tail++] = p - 1;
        }
        if (px < W - 1 && !pocketVisited[p + 1] && isInteriorBgCandidate(p + 1)) {
          pocketVisited[p + 1] = 1;
          compPixels[tail++] = p + 1;
        }
        if (py > 0 && !pocketVisited[p - W] && isInteriorBgCandidate(p - W)) {
          pocketVisited[p - W] = 1;
          compPixels[tail++] = p - W;
        }
        if (py < H - 1 && !pocketVisited[p + W] && isInteriorBgCandidate(p + W)) {
          pocketVisited[p + W] = 1;
          compPixels[tail++] = p + W;
        }
      }
      const area = tail;
      if (area < 8 || area > N * 0.25) continue;
      const compCx = sumX / area;
      const compCy = sumY / area;
      const relY = (compCy - fgMinY) / fgH;
      const offCenter = Math.abs(compCx - fgCx) > fgW * 0.12;
      const inUpperCollarZone = Math.abs(compCx - fgCx) <= fgW * 0.22 && relY < 0.28 && slot !== 'bottom';
      const isCollarTagOrButton = inUpperCollarZone || (!offCenter && area < Math.max(260, fgW * fgH * 0.008));
      if (isCollarTagOrButton) continue;
      if (offCenter || area >= 220 || (slot === 'bottom' && relY > 0.30)) {
        for (let k = 0; k < tail; k++) {
          alpha[compPixels[k]] = 0;
        }
      }
    }
  }

  // For white-on-white trousers/skirts, seal accidental highlight wash-out inside upper waistband/leg spans
  if (slot === 'bottom' && isWhiteOnWhite) {
    let fgMinY = H;
    let fgMaxY = -1;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        if (alpha[y * W + x] > 0) {
          if (y < fgMinY) fgMinY = y;
          if (y > fgMaxY) fgMaxY = y;
        }
      }
    }
    const pelvisEndY = fgMinY + Math.floor((fgMaxY - fgMinY + 1) * 0.34);
    for (let y = fgMinY; y <= pelvisEndY; y++) {
      let rowFirst = W;
      let rowLast = -1;
      for (let x = 0; x < W; x++) {
        if (alpha[y * W + x] > 0) {
          if (x < rowFirst) rowFirst = x;
          if (x > rowLast) rowLast = x;
        }
      }
      if (rowLast - rowFirst > 20) {
        for (let x = rowFirst; x <= rowLast; x++) alpha[y * W + x] = 255;
      }
    }
    const maxLegHole = Math.max(28, Math.floor(W * 0.13));
    const midX = Math.floor(W * 0.5);
    for (let y = pelvisEndY + 1; y <= fgMaxY; y++) {
      for (const [xStart, xEnd] of [[0, midX - 2], [midX + 2, W - 1]]) {
        let lastOn = -1;
        for (let x = xStart; x <= xEnd; x++) {
          if (alpha[y * W + x] > 0) {
            if (lastOn >= 0 && x - lastOn > 1 && x - lastOn <= maxLegHole) {
              for (let fx = lastOn + 1; fx < x; fx++) alpha[y * W + fx] = 255;
            }
            lastOn = x;
          }
        }
      }
    }
  }

  return { alpha, bg, isWhiteOnWhite: isLightGarment, isDarkGarment };
}

function removeTinyForegroundSpecks(alpha, W, H) {
  const N = W * H;
  const compIds = new Int32Array(N);
  const areas = [0];
  let nextId = 1;
  const q = new Int32Array(N);

  for (let i = 0; i < N; i++) {
    if (alpha[i] < 24 || compIds[i] !== 0) continue;
    const cid = nextId++;
    let head = 0;
    let tail = 0;
    compIds[i] = cid;
    q[tail++] = i;
    let area = 0;
    while (head < tail) {
      const p = q[head++];
      area++;
      const x = p % W;
      const y = (p - x) / W;
      if (x > 0 && alpha[p - 1] >= 24 && !compIds[p - 1]) { compIds[p - 1] = cid; q[tail++] = p - 1; }
      if (x < W - 1 && alpha[p + 1] >= 24 && !compIds[p + 1]) { compIds[p + 1] = cid; q[tail++] = p + 1; }
      if (y > 0 && alpha[p - W] >= 24 && !compIds[p - W]) { compIds[p - W] = cid; q[tail++] = p - W; }
      if (y < H - 1 && alpha[p + W] >= 24 && !compIds[p + W]) { compIds[p + W] = cid; q[tail++] = p + W; }
    }
    areas.push(area);
  }

  if (areas.length <= 2) return;
  let maxArea = 0;
  for (let cid = 1; cid < areas.length; cid++) {
    if (areas[cid] > maxArea) maxArea = areas[cid];
  }
  const minKeep = Math.max(12, maxArea * 0.025);
  for (let i = 0; i < N; i++) {
    if (compIds[i] > 0 && areas[compIds[i]] < minKeep) {
      alpha[i] = 0;
    }
  }
}

/**
 * 2-pass alpha edge color decontamination (linear unmixing against studio backdrop)
 * followed by crisp sub-pixel alpha anti-aliasing. Completely removes 1-2px bright white
 * halos along dark blazer/trouser/shoe edges without shrinking garment volume.
 */
function decontaminateAndFeatherEdges(rgba, alpha, W, H, bg, isWhiteOnWhite = false) {
  const N = W * H;

  const runDecontamPass = (neighborThresh, minCoverage, maxAlphaOut) => {
    // Identify pure interior solid pixels first so we sample authentic fabric colors
    const isInterior = new Uint8Array(N);
    for (let y = 1; y < H - 1; y++) {
      const rowOff = y * W;
      for (let x = 1; x < W - 1; x++) {
        const idx = rowOff + x;
        if (
          alpha[idx] >= 240 &&
          alpha[idx - 1] >= 240 &&
          alpha[idx + 1] >= 240 &&
          alpha[idx - W] >= 240 &&
          alpha[idx + W] >= 240
        ) {
          isInterior[idx] = 1;
        }
      }
    }

    const nextAlpha = new Uint8Array(alpha);
    for (let y = 1; y < H - 1; y++) {
      const rowOff = y * W;
      const invW = 1 / Math.max(1, W - 1);
      const lR = bg.leftBgR[y];
      const lG = bg.leftBgG[y];
      const lB = bg.leftBgB[y];
      const rR = bg.rightBgR[y];
      const rG = bg.rightBgG[y];
      const rB = bg.rightBgB[y];

      for (let x = 1; x < W - 1; x++) {
        const idx = rowOff + x;
        const a = alpha[idx];
        if (a === 0) continue;
        // Only touch boundary ring directly touching transparent/soft pixels
        if (
          alpha[idx - 1] >= neighborThresh &&
          alpha[idx + 1] >= neighborThresh &&
          alpha[idx - W] >= neighborThresh &&
          alpha[idx + W] >= neighborThresh
        ) {
          continue;
        }

        // Gather pure interior foreground color in 5x5 neighborhood
        let sumR = 0;
        let sumG = 0;
        let sumB = 0;
        let cnt = 0;
        const y0 = Math.max(0, y - 2);
        const y1 = Math.min(H - 1, y + 2);
        const x0 = Math.max(0, x - 2);
        const x1 = Math.min(W - 1, x + 2);
        for (let ny = y0; ny <= y1; ny++) {
          const nRow = ny * W;
          for (let nx = x0; nx <= x1; nx++) {
            const nIdx = nRow + nx;
            if (isInterior[nIdx]) {
              sumR += rgba[nIdx * 4];
              sumG += rgba[nIdx * 4 + 1];
              sumB += rgba[nIdx * 4 + 2];
              cnt++;
            }
          }
        }
        if (cnt === 0) continue;

        const fgR = sumR / cnt;
        const fgG = sumG / cnt;
        const fgB = sumB / cnt;
        const u = x * invW;
        const bgR = lR + (rR - lR) * u;
        const bgG = lG + (rG - lG) * u;
        const bgB = lB + (rB - lB) * u;

        const vR = fgR - bgR;
        const vG = fgG - bgG;
        const vB = fgB - bgB;
        const vLenSq = vR * vR + vG * vG + vB * vB;
        if (vLenSq < 30 * 30) continue;

        const r = rgba[idx * 4];
        const g = rgba[idx * 4 + 1];
        const b = rgba[idx * 4 + 2];
        const t = ((r - bgR) * vR + (g - bgG) * vG + (b - bgB) * vB) / vLenSq;

        // Check pixel actually sits near the linear blend line between bg and fg (avoid eroding bright trim details)
        const projR = bgR + vR * clamp(t, 0, 1);
        const projG = bgG + vG * clamp(t, 0, 1);
        const projB = bgB + vB * clamp(t, 0, 1);
        const perpDist = Math.hypot(r - projR, g - projG, b - projB);

        if (t < 0.92 && perpDist < 34) {
          if (t < minCoverage) {
            nextAlpha[idx] = 0;
          } else {
            rgba[idx * 4] = Math.round(fgR);
            rgba[idx * 4 + 1] = Math.round(fgG);
            rgba[idx * 4 + 2] = Math.round(fgB);
            nextAlpha[idx] = Math.min(a, Math.min(maxAlphaOut, Math.round(t * 255)));
          }
        }
      }
    }
    alpha.set(nextAlpha);
  };

  if (!isWhiteOnWhite) {
    // Pass 1: outer 1px edge touching alpha===0
    runDecontamPass(24, 0.28, 232);
    // Pass 2: inner 2nd pixel ring touching soft/removed fringe (kills 2px JPEG white rim on dark blazers!)
    runDecontamPass(140, 0.34, 245);
  }

  // Pass 3: crisp anti-aliased edge smoothing on alpha channel only
  const smoothed = new Uint8Array(N);
  for (let y = 0; y < H; y++) {
    const rowOff = y * W;
    for (let x = 0; x < W; x++) {
      const idx = rowOff + x;
      if (x === 0 || x === W - 1 || y === 0 || y === H - 1) {
        smoothed[idx] = alpha[idx];
        continue;
      }
      const c = alpha[idx];
      const n = alpha[idx - W];
      const s = alpha[idx + W];
      const w = alpha[idx - 1];
      const e = alpha[idx + 1];
      if (c === n && c === s && c === w && c === e) {
        smoothed[idx] = c;
      } else if (c === 0) {
        // Never re-grow alpha into cleared background pixels
        smoothed[idx] = 0;
      } else {
        smoothed[idx] = Math.round((c * 4 + n + s + w + e) / 8);
      }
    }
  }
  return smoothed;
}

/**
 * Strip model head/face/hair above collar on catalog photos showing a human model,
 * ONLY when a genuine skin-tone face/head cluster exists above a clear fabric collar step.
 */
function rgbToLabColor(r, g, b) {
  let sr = r / 255;
  let sg = g / 255;
  let sb = b / 255;
  sr = sr > 0.04045 ? ((sr + 0.055) / 1.055) ** 2.4 : sr / 12.92;
  sg = sg > 0.04045 ? ((sg + 0.055) / 1.055) ** 2.4 : sg / 12.92;
  sb = sb > 0.04045 ? ((sb + 0.055) / 1.055) ** 2.4 : sb / 12.92;

  const x = (sr * 0.4124 + sg * 0.3576 + sb * 0.1805) / 0.95047;
  const y = (sr * 0.2126 + sg * 0.7152 + sb * 0.0722) / 1.0;
  const z = (sr * 0.0193 + sg * 0.1192 + sb * 0.9505) / 1.08883;

  const f = (t) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
  const fx = f(x);
  const fy = f(y);
  const fz = f(z);
  return {
    L: 116 * fy - 16,
    a: 500 * (fx - fy),
    b: 200 * (fy - fz),
  };
}

function sanitizeModelHeadIfPresent(rgba, alpha, W, H, slot) {
  if (!['top', 'layer', 'dress'].includes(slot)) return false;

  let minY = H;
  let maxY = -1;
  let minX = W;
  let maxX = -1;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (alpha[y * W + x] >= 32) {
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
      }
    }
  }
  const fgH = maxY - minY + 1;
  const fgW = maxX - minX + 1;
  if (fgH < 40 || fgW < 24) return false;

  const fgCenterX = minX + fgW / 2;
  const topZoneEnd = minY + Math.floor(fgH * 0.32);
  const midZoneStart = minY + Math.floor(fgH * 0.34);
  const midZoneEnd = minY + Math.floor(fgH * 0.64);

  const torsoLs = [];
  const torsoAs = [];
  const torsoBs = [];
  const tStepX = Math.max(1, Math.floor(fgW / 24));
  const tStepY = Math.max(1, Math.floor((midZoneEnd - midZoneStart + 1) / 16));
  for (let y = midZoneStart; y <= midZoneEnd; y += tStepY) {
    for (let x = minX + Math.floor(fgW * 0.22); x <= maxX - Math.floor(fgW * 0.22); x += tStepX) {
      const idx = y * W + x;
      if (alpha[idx] >= 64) {
        const lab = rgbToLabColor(rgba[idx * 4], rgba[idx * 4 + 1], rgba[idx * 4 + 2]);
        torsoLs.push(lab.L);
        torsoAs.push(lab.a);
        torsoBs.push(lab.b);
      }
    }
  }
  if (torsoLs.length === 0) return false;
  torsoLs.sort((a, b) => a - b);
  torsoAs.sort((a, b) => a - b);
  torsoBs.sort((a, b) => a - b);
  const tMid = Math.floor(torsoLs.length / 2);
  const torsoLab = { L: torsoLs[tMid], a: torsoAs[tMid], b: torsoBs[tMid] };

  const N = W * H;
  const visited = new Uint8Array(N);
  const queue = new Int32Array(N);
  const candidateHeads = [];

  for (let sy = minY; sy <= topZoneEnd; sy++) {
    for (let sx = minX; sx <= maxX; sx++) {
      const sIdx = sy * W + sx;
      if (visited[sIdx] || alpha[sIdx] < 32) continue;
      if (!isSkinPixel(rgba[sIdx * 4], rgba[sIdx * 4 + 1], rgba[sIdx * 4 + 2])) continue;

      let qHead = 0;
      let qTail = 0;
      queue[qTail++] = sIdx;
      visited[sIdx] = 1;

      let cMinX = sx;
      let cMaxX = sx;
      let cMinY = sy;
      let cMaxY = sy;
      let sumL = 0;
      let sumA = 0;
      let sumB = 0;
      let count = 0;

      while (qHead < qTail) {
        const p = queue[qHead++];
        const px = p % W;
        const py = (p - px) / W;
        if (px < cMinX) cMinX = px;
        if (px > cMaxX) cMaxX = px;
        if (py < cMinY) cMinY = py;
        if (py > cMaxY) cMaxY = py;
        const lab = rgbToLabColor(rgba[p * 4], rgba[p * 4 + 1], rgba[p * 4 + 2]);
        sumL += lab.L;
        sumA += lab.a;
        sumB += lab.b;
        count++;

        const neigh = [
          px > minX ? p - 1 : -1,
          px < maxX ? p + 1 : -1,
          py > minY ? p - W : -1,
          py < topZoneEnd ? p + W : -1,
        ];
        for (let k = 0; k < 4; k++) {
          const nIdx = neigh[k];
          if (nIdx >= 0 && !visited[nIdx] && alpha[nIdx] >= 32) {
            if (isSkinPixel(rgba[nIdx * 4], rgba[nIdx * 4 + 1], rgba[nIdx * 4 + 2])) {
              visited[nIdx] = 1;
              queue[qTail++] = nIdx;
            }
          }
        }
      }

      const compW = cMaxX - cMinX + 1;
      const compH = cMaxY - cMinY + 1;
      const compCx = (cMinX + cMaxX) / 2;

      if (
        count >= 16 &&
        compW <= fgW * 0.36 &&
        Math.abs(compCx - fgCenterX) <= fgW * 0.16 &&
        cMinY <= minY + Math.max(8, Math.floor(fgH * 0.10)) &&
        compH >= Math.max(6, Math.floor(fgH * 0.05)) &&
        compH <= Math.floor(fgH * 0.30)
      ) {
        const headL = sumL / count;
        const headA = sumA / count;
        const headB = sumB / count;
        const deltaE = Math.hypot(headL - torsoLab.L, headA - torsoLab.a, headB - torsoLab.b);
        if (deltaE > 18) {
          candidateHeads.push({ cMinX, cMaxX, cMinY, cMaxY });
        }
      }
    }
  }

  if (candidateHeads.length === 0) return false;

  let stripped = false;
  for (const ch of candidateHeads) {
    const padX = Math.max(6, Math.round((ch.cMaxX - ch.cMinX + 1) * 0.35));
    const bandMinX = Math.max(minX, ch.cMinX - padX);
    const bandMaxX = Math.min(maxX, ch.cMaxX + padX);
    for (let y = minY; y <= ch.cMaxY; y++) {
      for (let x = bandMinX; x <= bandMaxX; x++) {
        const idx = y * W + x;
        if (alpha[idx] > 0) {
          alpha[idx] = 0;
          stripped = true;
        }
      }
    }
  }
  return stripped;
}

/**
 * Analyze trimmed garment silhouette for:
 *   - Core torso / shoulder / waist width fractions
 *   - Collar dip and shoulder seam top offsets
 *   - Sleeve classification ('long' | 'short' | 'sleeveless') + exact left & right cuff positions, widths & angles
 *   - Trouser leg channels (mid-leg AND hem-level for exact shoe alignment)
 *   - Single side-profile shoe detection + toe direction
 *   - Open V-neck blazer interior cavity detection (for revealing inner shirts/polos)
 */
function analyzeTrimmedGarment(rgba, alpha, W, H, slot, garment = {}) {
  let minX = W;
  let maxX = -1;
  let minY = H;
  let maxY = -1;
  for (let y = 0; y < H; y++) {
    const rowOff = y * W;
    for (let x = 0; x < W; x++) {
      if (alpha[rowOff + x] >= 24) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  if (maxX <= minX || maxY <= minY) {
    return null;
  }

  const trimW = maxX - minX + 1;
  const trimH = maxY - minY + 1;
  const centerX = minX + trimW / 2;

  const midCoreWidths = [];
  const topCoreWidths = [];
  const shoulderWidths = [];
  const leftLegCenters = [];
  const rightLegCenters = [];
  const legHalfWidths = [];
  const hemLeftCenters = [];
  const hemRightCenters = [];
  const hemHalfWidths = [];
  let legScanRows = 0;
  let shoeSingleRows = 0;
  let shoeScanRows = 0;

  // Row-by-row silhouette tracking for sleeve & cuff detection
  const rowSegs = new Array(trimH);
  const rowSpanLeft = new Int32Array(trimH).fill(-1);
  const rowSpanRight = new Int32Array(trimH).fill(-1);

  for (let dy = 0; dy < trimH; dy++) {
    const y = minY + dy;
    const t = dy / Math.max(1, trimH - 1);

    const segs = [];
    let inSeg = false;
    let sStart = 0;
    const rowOff = y * W;
    for (let x = minX; x <= maxX; x++) {
      const op = alpha[rowOff + x] >= 32;
      if (op && !inSeg) {
        inSeg = true;
        sStart = x;
      } else if (!op && inSeg) {
        inSeg = false;
        segs.push({ start: sStart, end: x - 1, width: x - sStart });
      }
    }
    if (inSeg) segs.push({ start: sStart, end: maxX, width: maxX - sStart + 1 });
    rowSegs[dy] = segs;
    if (segs.length === 0) continue;

    rowSpanLeft[dy] = segs[0].start;
    rowSpanRight[dy] = segs[segs.length - 1].end;

    const centerSeg = segs.reduce((best, seg) => {
      const cBest = centerX >= best.start && centerX <= best.end ? 0 : Math.abs((best.start + best.end) / 2 - centerX);
      const cSeg = centerX >= seg.start && centerX <= seg.end ? 0 : Math.abs((seg.start + seg.end) / 2 - centerX);
      return cSeg < cBest ? seg : best;
    });

    if (t >= 0.08 && t <= 0.22) shoulderWidths.push(centerSeg.width);
    if (t >= 0.04 && t <= 0.16) topCoreWidths.push(segs.reduce((s, g) => s + g.width, 0));
    if (t >= 0.45 && t <= 0.78) midCoreWidths.push(centerSeg.width);

    if (slot === 'bottom' && t >= 0.46 && t <= 0.96) {
      legScanRows++;
      const minLegW = Math.max(4, trimW * 0.08);
      const wideSegs = segs.filter((s) => s.width >= minLegW);
      if (wideSegs.length >= 2) {
        const leftSeg = wideSegs[0];
        const rightSeg = wideSegs[wideSegs.length - 1];
        const innerGap = rightSeg.start - leftSeg.end - 1;
        if (innerGap >= Math.max(3, trimW * 0.03)) {
          const lc = ((leftSeg.start + leftSeg.end) / 2 - minX) / trimW;
          const rc = ((rightSeg.start + rightSeg.end) / 2 - minX) / trimW;
          const hw = ((leftSeg.width + rightSeg.width) / 4) / trimW;
          if (t <= 0.90) {
            leftLegCenters.push(lc);
            rightLegCenters.push(rc);
            legHalfWidths.push(hw);
          }
          if (t >= 0.84) {
            hemLeftCenters.push(lc);
            hemRightCenters.push(rc);
            hemHalfWidths.push(hw);
          }
        }
      }
    }

    if (slot === 'shoes' && t >= 0.54 && t <= 0.88) {
      shoeScanRows++;
      const majorSegs = segs.filter((s) => s.width >= Math.max(4, trimW * 0.10));
      if (majorSegs.length === 1) shoeSingleRows++;
    }
  }

  const pickMedian = (arr, fallback) => {
    if (!arr.length) return fallback;
    const s = [...arr].sort((a, b) => a - b);
    return s[Math.floor(s.length / 2)];
  };

  // Detect neckline dip & shoulder seam top for upper garments
  let collarDipFrac = 0;
  let shoulderSeamTopFrac = 0.03;
  let sleeves = null;
  let blazerVOpening = null;

  if (['top', 'layer', 'dress'].includes(slot)) {
    const cX0 = clamp(Math.floor(minX + trimW * 0.45), minX, maxX);
    const cX1 = clamp(Math.ceil(minX + trimW * 0.55), cX0, maxX);
    let centerTopDy = 0;
    for (let dy = 0; dy < Math.floor(trimH * 0.28); dy++) {
      let colHits = 0;
      for (let x = cX0; x <= cX1; x++) {
        if (alpha[(minY + dy) * W + x] >= 48) colHits++;
      }
      if (colHits >= Math.max(1, (cX1 - cX0 + 1) * 0.5)) {
        centerTopDy = dy;
        break;
      }
    }
    collarDipFrac = clamp(centerTopDy / Math.max(1, trimH), 0, 0.18);

    // Probe shoulder seam at 26% and 74% across the torso width
    const probeXs = [
      clamp(Math.round(minX + trimW * 0.27), minX, maxX),
      clamp(Math.round(minX + trimW * 0.73), minX, maxX),
    ];
    const shDys = [];
    for (const px of probeXs) {
      for (let dy = 0; dy < Math.floor(trimH * 0.35); dy++) {
        if (alpha[(minY + dy) * W + px] >= 48) {
          shDys.push(dy / Math.max(1, trimH));
          break;
        }
      }
    }
    if (shDys.length > 0) {
      shoulderSeamTopFrac = clamp(shDys.reduce((a, b) => a + b, 0) / shDys.length, 0.01, 0.18);
    }

    // ─── Sleeve Classification & Exact Cuff Geometry Detection ─────────────
    sleeves = detectGarmentSleeves(rowSegs, rowSpanLeft, rowSpanRight, minX, trimW, trimH, slot, garment);

    // ─── Open V-Neck Blazer Cavity Detection (image-driven) ────────────────
    if (slot === 'layer') {
      const label = `${garment.category || ''} ${garment.subCategory || ''} ${garment.name || ''}`.toLowerCase();
      if (/blazer|suit\s*jacket|sport\s*coat|tuxedo/.test(label)) {
        blazerVOpening = detectBlazerVOpening(rgba, alpha, W, minX, minY, trimW, trimH);
      }
    }
  }

  const torsoCoreWidth = pickMedian(midCoreWidths, trimW * 0.72);
  const waistSpanWidth = pickMedian(topCoreWidths, trimW * 0.85);
  const shoulderSpanWidth = pickMedian(shoulderWidths, trimW * 0.82);

  let legChannels = null;
  if (slot === 'bottom' && legScanRows > 0 && leftLegCenters.length >= Math.max(4, legScanRows * 0.35)) {
    const midL = clamp(pickMedian(leftLegCenters, 0.30), 0.15, 0.46);
    const midR = clamp(pickMedian(rightLegCenters, 0.70), 0.54, 0.85);
    const midHW = clamp(pickMedian(legHalfWidths, 0.15), 0.07, 0.24);
    legChannels = {
      leftCenterFrac: midL,
      rightCenterFrac: midR,
      legHalfWidthFrac: midHW,
      hemLeftCenterFrac: hemLeftCenters.length >= 3 ? clamp(pickMedian(hemLeftCenters, midL), 0.15, 0.46) : midL,
      hemRightCenterFrac: hemRightCenters.length >= 3 ? clamp(pickMedian(hemRightCenters, midR), 0.54, 0.85) : midR,
      hemHalfWidthFrac: hemHalfWidths.length >= 3 ? clamp(pickMedian(hemHalfWidths, midHW), 0.06, 0.24) : midHW,
    };
  }

  const aspectRatio = trimW / Math.max(1, trimH);
  const isSingleShoe =
    slot === 'shoes' &&
    aspectRatio > 1.28 &&
    shoeScanRows > 0 &&
    shoeSingleRows / shoeScanRows >= 0.75;

  // Detect toe direction for single side-profile shoe (heel is taller on upper-half mass than toe)
  let shoeToePointsRight = true;
  if (isSingleShoe) {
    let leftUpperMass = 0;
    let rightUpperMass = 0;
    const upperEndY = minY + Math.floor(trimH * 0.52);
    const splitX = Math.floor(minX + trimW * 0.5);
    for (let y = minY; y < upperEndY; y++) {
      const rowOff = y * W;
      for (let x = minX; x <= maxX; x++) {
        if (alpha[rowOff + x] >= 48) {
          if (x < splitX) leftUpperMass++;
          else rightUpperMass++;
        }
      }
    }
    shoeToePointsRight = leftUpperMass >= rightUpperMass;
  }

  return {
    cropBox: { left: minX, top: minY, width: trimW, height: trimH },
    trimW,
    trimH,
    aspectRatio,
    collarDipFrac,
    shoulderSeamTopFrac,
    coreWidthFrac: clamp(torsoCoreWidth / Math.max(1, trimW), 0.35, 1.0),
    waistWidthFrac: clamp(waistSpanWidth / Math.max(1, trimW), 0.4, 1.0),
    shoulderWidthFrac: clamp(shoulderSpanWidth / Math.max(1, trimW), 0.4, 1.0),
    ...(sleeves ? { sleeves } : {}),
    ...(blazerVOpening ? { blazerVOpening } : {}),
    ...(legChannels ? { legChannels } : {}),
    ...(isSingleShoe ? { isSingleShoe, shoeToePointsRight } : {}),
  };
}

/**
 * Classify garment sleeve type ('long' | 'short' | 'sleeveless') and locate exact
 * left & right sleeve cuff centers, widths, and sleeve exit angles from the alpha silhouette.
 */
function detectGarmentSleeves(rowSegs, rowSpanLeft, rowSpanRight, minX, trimW, trimH, slot, garment = {}) {
  const label = `${garment.category || ''} ${garment.subCategory || ''} ${garment.name || ''}`.toLowerCase();
  const centerX = minX + trimW * 0.5;

  // Measure outer span in upper half vs lower half
  const spanAt = (dy) => (rowSpanLeft[dy] >= 0 ? rowSpanRight[dy] - rowSpanLeft[dy] + 1 : 0);
  let maxUpperSpan = 0;
  let maxLowerSpan = 0;
  let separatedLowerRows = 0;
  let lowerTotalRows = 0;

  const yUpper0 = Math.floor(trimH * 0.18);
  const yUpper1 = Math.floor(trimH * 0.48);
  const yLower0 = Math.floor(trimH * 0.62);
  const yLower1 = Math.floor(trimH * 0.96);

  for (let dy = yUpper0; dy <= yUpper1; dy++) {
    const sp = spanAt(dy);
    if (sp > maxUpperSpan) maxUpperSpan = sp;
  }

  // Track detached left/right sleeve segments in lower half
  const leftSleeveTrace = [];
  const rightSleeveTrace = [];

  for (let dy = Math.floor(trimH * 0.40); dy < trimH; dy++) {
    const segs = rowSegs[dy] || [];
    if (dy >= yLower0 && dy <= yLower1) {
      lowerTotalRows++;
      const sp = spanAt(dy);
      if (sp > maxLowerSpan) maxLowerSpan = sp;
    }
    const wideSegs = segs.filter((s) => s.width >= Math.max(4, trimW * 0.045));
    if (wideSegs.length >= 2) {
      const first = wideSegs[0];
      const last = wideSegs[wideSegs.length - 1];
      const firstCx = (first.start + first.end) * 0.5;
      const lastCx = (last.start + last.end) * 0.5;
      // Left detached sleeve sits clearly to the left of torso center
      if (firstCx < centerX - trimW * 0.22 && first.width <= trimW * 0.30) {
        leftSleeveTrace.push({ dy, start: first.start, end: first.end, cx: firstCx, width: first.width });
        if (dy >= yLower0) separatedLowerRows++;
      }
      if (lastCx > centerX + trimW * 0.22 && last.width <= trimW * 0.30) {
        rightSleeveTrace.push({ dy, start: last.start, end: last.end, cx: lastCx, width: last.width });
      }
    }
  }

  // Measure torso core width around waist (t = 0.55..0.72)
  const coreSamples = [];
  for (let dy = Math.floor(trimH * 0.55); dy <= Math.floor(trimH * 0.72); dy++) {
    const segs = rowSegs[dy] || [];
    if (!segs.length) continue;
    const cSeg = segs.reduce((b, s) =>
      Math.abs((s.start + s.end) * 0.5 - centerX) < Math.abs((b.start + b.end) * 0.5 - centerX) ? s : b
    );
    coreSamples.push(cSeg.width);
  }
  coreSamples.sort((a, b) => a - b);
  const torsoCoreW = coreSamples.length ? coreSamples[Math.floor(coreSamples.length / 2)] : trimW * 0.65;

  // Detect abrupt inward step (signature of short sleeves ending around mid-bicep t=0.32..0.58)
  let shortSleeveDropDy = -1;
  const maxSpanDropThresh = maxUpperSpan * 0.78;
  for (let dy = Math.floor(trimH * 0.32); dy <= Math.floor(trimH * 0.62); dy++) {
    const sp = spanAt(dy);
    if (sp > 0 && sp <= maxSpanDropThresh && maxUpperSpan >= torsoCoreW * 1.18) {
      shortSleeveDropDy = dy;
      break;
    }
  }

  const lowerSpanRatio = maxLowerSpan / Math.max(1, maxUpperSpan);
  const hasLowerSeparatedSleeves = separatedLowerRows >= Math.max(5, lowerTotalRows * 0.14);
  const explicitShort = /\b(t-?shirt|tee|short[\s-]*sleeve|tank|vest|sleeveless|camisole)\b/.test(label);
  const explicitSleeveless = /\b(tank|sleeveless|vest|gilet|camisole)\b/.test(label);

  let type;
  if (explicitSleeveless) {
    type = 'sleeveless';
  } else if (
    hasLowerSeparatedSleeves ||
    (slot === 'layer' && lowerSpanRatio >= 0.78) ||
    (!explicitShort && lowerSpanRatio >= 0.84 && maxLowerSpan >= torsoCoreW * 1.12)
  ) {
    type = 'long';
  } else if (shortSleeveDropDy > 0 || (maxUpperSpan >= torsoCoreW * 1.16 && lowerSpanRatio < 0.80)) {
    type = 'short';
  } else if (slot === 'layer') {
    type = 'long';
  } else if (maxUpperSpan < torsoCoreW * 1.10 && trimW / Math.max(1, trimH) < 0.72) {
    type = 'sleeveless';
  } else {
    // Check if flush long sleeves exist (e.g. narrow knitwear with arms flush to torso)
    type = lowerSpanRatio >= 0.82 && !explicitShort ? 'long' : 'short';
  }

  if (type === 'sleeveless') {
    return { type: 'sleeveless', leftCuff: null, rightCuff: null };
  }

  if (type === 'short') {
    const exitDy = shortSleeveDropDy > 0 ? Math.max(Math.floor(trimH * 0.28), shortSleeveDropDy - 3) : Math.floor(trimH * 0.44);
    const lX = rowSpanLeft[exitDy] >= 0 ? rowSpanLeft[exitDy] + trimW * 0.08 : minX + trimW * 0.14;
    const rX = rowSpanRight[exitDy] >= 0 ? rowSpanRight[exitDy] - trimW * 0.08 : minX + trimW * 0.86;
    return {
      type: 'short',
      leftCuff: { xFrac: clamp((lX - minX) / trimW, 0.05, 0.35), yFrac: exitDy / trimH, widthFrac: 0.14, angleDeg: 10 },
      rightCuff: { xFrac: clamp((rX - minX) / trimW, 0.65, 0.95), yFrac: exitDy / trimH, widthFrac: 0.14, angleDeg: -10 },
    };
  }

  // Long sleeve: locate exact cuff termination row using BOTH outer silhouette edge AND detached sleeve trace
  const extractCuffFromTrace = (trace, isLeft) => {
    // 1. Scan outer silhouette edge from t=0.55 downward to find the true bottom of the sleeve
    //    (handles both separated sleeves AND blazers/jackets where sleeves brush against hip pockets!)
    const scanStart = Math.floor(trimH * 0.55);
    const refWindow = [];
    for (let dy = scanStart; dy <= Math.min(trimH - 1, Math.floor(trimH * 0.74)); dy++) {
      const e = isLeft ? rowSpanLeft[dy] : rowSpanRight[dy];
      if (e >= 0) refWindow.push(e);
    }
    refWindow.sort((a, b) => a - b);
    // Outermost sustained sleeve boundary on this side
    const refOuter = refWindow.length
      ? isLeft
        ? refWindow[Math.floor(refWindow.length * 0.20)]
        : refWindow[Math.floor(refWindow.length * 0.80)]
      : isLeft
        ? minX
        : minX + trimW - 1;

    let edgeCuffDy = trimH - 3;
    for (let dy = Math.floor(trimH * 0.66); dy < trimH; dy++) {
      const e = isLeft ? rowSpanLeft[dy] : rowSpanRight[dy];
      if (e < 0) {
        edgeCuffDy = Math.max(scanStart, dy - 1);
        break;
      }
      const inwardStep = isLeft ? e - refOuter : refOuter - e;
      if (inwardStep >= trimW * 0.08) {
        edgeCuffDy = Math.max(Math.floor(trimH * 0.66), dy - 2);
        break;
      }
    }

    // 2. If detached sleeve trace reaches near edgeCuffDy (within 8% height), use exact detached segment geometry!
    const traceTail = trace.length >= 6 ? trace[trace.length - 1] : null;
    if (traceTail && traceTail.dy >= edgeCuffDy - Math.round(trimH * 0.08)) {
      const cuffBottomDy = traceTail.dy;
      const sampleDy = Math.max(trace[0].dy, cuffBottomDy - Math.max(3, Math.round(trimH * 0.025)));
      const upperDy = Math.max(trace[0].dy, cuffBottomDy - Math.max(12, Math.round(trimH * 0.16)));

      const cuffEntry = trace.find((e) => e.dy >= sampleDy) || traceTail;
      const upperEntry = trace.find((e) => e.dy >= upperDy) || trace[0];

      const dx = cuffEntry.cx - upperEntry.cx;
      const dy = Math.max(6, cuffEntry.dy - upperEntry.dy);
      const angleDeg = clamp((-Math.atan2(dx, dy) * 180) / Math.PI, -26, 26);

      return {
        xFrac: clamp((cuffEntry.cx - minX) / trimW, isLeft ? 0.03 : 0.68, isLeft ? 0.32 : 0.97),
        yFrac: clamp((cuffBottomDy - 2) / trimH, 0.70, 0.99),
        widthFrac: clamp(cuffEntry.width / trimW, 0.07, 0.24),
        angleDeg: round1(angleDeg),
      };
    }

    // 3. Otherwise use outer silhouette cuff termination row (e.g. blazers where lower sleeve touches pocket!)
    const sampleDy = Math.max(scanStart, edgeCuffDy - Math.max(4, Math.round(trimH * 0.03)));
    const upperDy = Math.max(Math.floor(trimH * 0.48), edgeCuffDy - Math.max(16, Math.round(trimH * 0.18)));
    // Estimate sleeve cuff width from any upper detached trace if available, else anatomical default 12.5%
    const traceWidths = trace.map((e) => e.width).sort((a, b) => a - b);
    const estCuffW = traceWidths.length >= 4
      ? clamp(traceWidths[Math.floor(traceWidths.length * 0.5)], trimW * 0.08, trimW * 0.18)
      : clamp(trimW * 0.125, 10, trimW * 0.19);
    const edgeSample = isLeft ? rowSpanLeft[sampleDy] : rowSpanRight[sampleDy];
    const edgeUpper = isLeft ? rowSpanLeft[upperDy] : rowSpanRight[upperDy];
    const cx = (edgeSample >= 0 ? edgeSample : refOuter) + (isLeft ? estCuffW * 0.5 : -estCuffW * 0.5);
    const upperCx = (edgeUpper >= 0 ? edgeUpper : cx) + (isLeft ? estCuffW * 0.5 : -estCuffW * 0.5);
    const angleDeg = clamp((-Math.atan2(cx - upperCx, Math.max(8, sampleDy - upperDy)) * 180) / Math.PI, -22, 22);

    return {
      xFrac: clamp((cx - minX) / trimW, isLeft ? 0.04 : 0.72, isLeft ? 0.28 : 0.96),
      yFrac: clamp((edgeCuffDy - 2) / trimH, 0.70, 0.99),
      widthFrac: clamp(estCuffW / trimW, 0.08, 0.20),
      angleDeg: round1(angleDeg),
    };
  };

  let leftCuff = extractCuffFromTrace(leftSleeveTrace, true);
  let rightCuff = extractCuffFromTrace(rightSleeveTrace, false);

  // Symmetry sanity check: if one side detected a real detached sleeve and the other drifted badly, mirror gracefully
  if (Math.abs(leftCuff.yFrac - rightCuff.yFrac) > 0.16) {
    const targetY = Math.max(leftCuff.yFrac, rightCuff.yFrac);
    if (leftSleeveTrace.length > rightSleeveTrace.length) {
      rightCuff = { ...rightCuff, yFrac: targetY };
    } else {
      leftCuff = { ...leftCuff, yFrac: targetY };
    }
  }

  return { type: 'long', leftCuff, rightCuff };
}

/**
 * Image-driven open V-neck blazer interior cavity detector.
 * Detects whether a single-breasted tailored blazer/suit jacket has a clearly darker
 * recessed inner back-lining triangle between brighter left & right lapels above the button,
 * returning exact normalized V polygon vertices (or null if closed/ambiguous).
 */
function detectBlazerVOpening(rgba, alpha, W, minX, minY, trimW, trimH) {
  if (trimW < 60 || trimH < 80) return null;
  const cx = minX + trimW * 0.5;

  // Measure outer lapel fabric luminance (left & right lapels around t = 0.18..0.34)
  const lapelLumas = [];
  for (let dy = Math.floor(trimH * 0.18); dy <= Math.floor(trimH * 0.34); dy += 2) {
    const y = minY + dy;
    for (const frac of [0.36, 0.38, 0.62, 0.64]) {
      const x = Math.round(minX + trimW * frac);
      const idx = y * W + x;
      if (alpha[idx] >= 180) {
        lapelLumas.push(0.299 * rgba[idx * 4] + 0.587 * rgba[idx * 4 + 1] + 0.114 * rgba[idx * 4 + 2]);
      }
    }
  }
  if (lapelLumas.length < 10) return null;
  lapelLumas.sort((a, b) => a - b);
  const lapelMed = lapelLumas[Math.floor(lapelLumas.length * 0.5)];

  // Scan rows from collar (t=0.06) down to mid-chest (t=0.48) to find recessed cavity span
  let validRows = 0;
  let apexDy = -1;
  let topYFrac = 0.055;
  let topLeftFrac = 0.425;
  let topRightFrac = 0.575;
  let foundTop = false;
  const leftEdges = [];
  const rightEdges = [];

  const contrastThresh = lapelMed < 65 ? 4.2 : 8.0;
  let hasNeckBrandTag = false;
  for (let dy = Math.floor(trimH * 0.03); dy <= Math.floor(trimH * 0.13); dy++) {
    const y = minY + dy;
    for (let x = Math.floor(cx - trimW * 0.06); x <= Math.ceil(cx + trimW * 0.06); x++) {
      const idx = y * W + x;
      if (alpha[idx] >= 180) {
        const l = 0.299 * rgba[idx * 4] + 0.587 * rgba[idx * 4 + 1] + 0.114 * rgba[idx * 4 + 2];
        if (l - lapelMed > 48) {
          hasNeckBrandTag = true;
          break;
        }
      }
    }
    if (hasNeckBrandTag) break;
  }

  for (let dy = Math.floor(trimH * 0.06); dy <= Math.floor(trimH * 0.46); dy++) {
    const t = dy / trimH;
    const y = minY + dy;
    const maxHalfW = trimW * clamp(0.105 * (1 - (t - 0.05) / 0.44), 0.012, 0.11);
    const xStart = Math.max(minX, Math.floor(cx - maxHalfW));
    const xEnd = Math.min(minX + trimW - 1, Math.ceil(cx + maxHalfW));

    // Recessed blazer V-lining can be either darker (matte lining) OR lighter (satin sheen lining) than matte lapels
    let cavityPx = 0;
    let total = 0;
    let leftCav = -1;
    let rightCav = -1;
    for (let x = xStart; x <= xEnd; x++) {
      const idx = y * W + x;
      total++;
      const l = 0.299 * rgba[idx * 4] + 0.587 * rgba[idx * 4 + 1] + 0.114 * rgba[idx * 4 + 2];
      const isTagTop = hasNeckBrandTag && t <= 0.14 && l - lapelMed > 45;
      if (alpha[idx] < 64 || Math.abs(l - lapelMed) >= contrastThresh || isTagTop) {
        cavityPx++;
        if (leftCav < 0) leftCav = x;
        rightCav = x;
      }
    }
    if (total > 0 && cavityPx / total >= 0.38 && rightCav - leftCav >= 4) {
      validRows++;
      apexDy = dy;
      if (!foundTop && dy >= Math.floor(trimH * 0.07)) {
        foundTop = true;
        topYFrac = t;
      }
      if (t <= 0.16) {
        leftEdges.push((leftCav - minX) / trimW);
        rightEdges.push((rightCav - minX) / trimW);
      }
    } else if (validRows >= 10 && t >= 0.24) {
      break;
    }
  }

  if (validRows < Math.max(12, trimH * 0.16) || apexDy < Math.floor(trimH * 0.26)) {
    return null;
  }

  if (leftEdges.length >= 3) {
    leftEdges.sort((a, b) => a - b);
    rightEdges.sort((a, b) => a - b);
    topLeftFrac = clamp(leftEdges[Math.floor(leftEdges.length * 0.5)], 0.40, 0.46);
    topRightFrac = clamp(rightEdges[Math.floor(rightEdges.length * 0.5)], 0.54, 0.60);
  }

  return {
    topYFrac: clamp(topYFrac, 0.045, 0.10),
    apexYFrac: clamp((apexDy - 2) / trimH, 0.28, 0.46),
    topLeftXFrac: topLeftFrac,
    topRightXFrac: topRightFrac,
    apexXFrac: 0.495,
  };
}

/**
 * Carve out the detected V-neck interior cavity of an open blazer/suit jacket when an
 * inner top (shirt/polo/tee) is worn underneath, with crisp 2.5px anti-aliased edges
 * and subtle lapel bevel shading so the inner top shows through naturally!
 */
function applyBlazerVOpeningCutout(rgba, W, H, vOpening) {
  if (!vOpening) return;
  const topY = Math.round(vOpening.topYFrac * H);
  const apexY = Math.round(vOpening.apexYFrac * H);
  if (apexY <= topY + 12) return;

  const topL = vOpening.topLeftXFrac * W;
  const topR = vOpening.topRightXFrac * W;
  const apexX = vOpening.apexXFrac * W;
  const featherPx = 2.6;

  for (let y = Math.max(0, topY - 4); y <= Math.min(H - 1, apexY + 2); y++) {
    const t = clamp((y - topY) / Math.max(1, apexY - topY), 0, 1);
    // Slight realistic lapel roll curvature (concave slightly inward near gorge)
    const curveT = Math.pow(t, 0.92);
    const leftEdge = lerp(topL, apexX, curveT);
    const rightEdge = lerp(topR, apexX, curveT);
    const topFade = y < topY ? clamp((topY - y) / 4, 0, 1) : 0;

    const x0 = Math.max(0, Math.floor(leftEdge - featherPx - 2));
    const x1 = Math.min(W - 1, Math.ceil(rightEdge + featherPx + 2));
    const rowOff = y * W;

    for (let x = x0; x <= x1; x++) {
      const idx = rowOff + x;
      const curA = rgba[idx * 4 + 3];
      if (curA === 0) continue;

      const distInside = Math.min(x - leftEdge, rightEdge - x);
      if (distInside > featherPx) {
        rgba[idx * 4 + 3] = Math.round(curA * topFade);
      } else if (distInside > -featherPx) {
        const edgeKeep = clamp((featherPx - distInside) / (2 * featherPx), 0, 1);
        const keep = Math.max(topFade, edgeKeep);
        rgba[idx * 4 + 3] = Math.round(curA * keep);
        // Subtle lapel-edge bevel depth shading right on the lapel lip
        if (edgeKeep > 0.35 && edgeKeep < 0.95) {
          rgba[idx * 4] = Math.round(rgba[idx * 4] * 0.90);
          rgba[idx * 4 + 1] = Math.round(rgba[idx * 4 + 1] * 0.90);
          rgba[idx * 4 + 2] = Math.round(rgba[idx * 4 + 2] * 0.90);
        }
      }
    }
  }
}

export async function prepareGarmentCutout(garment, options = {}) {
  const slot = garment?.slot || 'top';
  if (!VALID_SLOTS.has(slot)) {
    throw createCodedError(`Invalid garment slot: ${slot}`, 400, 'invalid_slot');
  }

  const labelKey = `${garment.category || ''}|${garment.subCategory || ''}|${garment.name || ''}`;
  const uriKey = typeof garment.imageUri === 'string'
    ? crypto.createHash('sha256').update(`${garment.imageUri}|${slot}|${labelKey}`).digest('hex')
    : crypto.randomUUID();

  if (!options.bypassCache) {
    const cached = lruGet(garmentPrepCache, uriKey);
    if (cached) return { ...cached, cacheHit: true };
    if (inFlightGarmentPrep.has(uriKey)) {
      const shared = await inFlightGarmentPrep.get(uriKey);
      return { ...shared, cacheHit: true };
    }
  }

  const runPrep = async () => {

  const rawBuf = await loadSafeImageBuffer(garment.imageUri, {
    allowLocalFiles: Boolean(options.allowLocalFiles),
    allowRawBase64: false,
    fetchImpl: options.fetchImpl,
    dnsLookup: options.dnsLookup,
  });

  let meta;
  try {
    meta = await sharp(rawBuf, { limitInputPixels: MAX_INPUT_PIXELS }).rotate().metadata();
  } catch {
    throw createCodedError(`Unreadable garment image for ${garment.id || slot}`, 422, 'invalid_garment_image');
  }
  if (!meta?.width || !meta?.height || meta.width < 16 || meta.height < 16) {
    throw createCodedError(`Garment image too small for ${garment.id || slot}`, 422, 'invalid_garment_image');
  }

  let rgba;
  let info;
  try {
    ({ data: rgba, info } = await sharp(rawBuf, { limitInputPixels: MAX_INPUT_PIXELS })
      .rotate()
      .resize(640, 640, { fit: 'inside', withoutEnlargement: true })
      .ensureAlpha()
      .raw()
      .toBuffer({ resolveWithObject: true }));
  } catch {
    throw createCodedError(`Unreadable garment image for ${garment.id || slot}`, 422, 'invalid_garment_image');
  }

  const W = info.width;
  const H = info.height;
  const N = W * H;

  let borderTrans = 0;
  let borderTotal = 0;
  for (let x = 0; x < W; x++) {
    borderTotal += 2;
    if (rgba[x * 4 + 3] < 250) borderTrans++;
    if (rgba[((H - 1) * W + x) * 4 + 3] < 250) borderTrans++;
  }
  for (let y = 0; y < H; y++) {
    borderTotal += 2;
    if (rgba[y * W * 4 + 3] < 250) borderTrans++;
    if (rgba[(y * W + W - 1) * 4 + 3] < 250) borderTrans++;
  }

  const hasRealAlpha = borderTrans > borderTotal * 0.1;
  let alpha = new Uint8Array(N);
  if (hasRealAlpha) {
    for (let i = 0; i < N; i++) alpha[i] = rgba[i * 4 + 3];
  } else {
    const matte = removeStudioBackground(rgba, W, H, slot);
    alpha = decontaminateAndFeatherEdges(rgba, matte.alpha, W, H, matte.bg, matte.isWhiteOnWhite);
  }

  const modelHeadStripped = sanitizeModelHeadIfPresent(rgba, alpha, W, H, slot);
  removeTinyForegroundSpecks(alpha, W, H);
  // NOTE: Intentionally NO fillUpperArmholeGaps() — armhole background gaps stay cleanly transparent!

  let metrics = analyzeTrimmedGarment(rgba, alpha, W, H, slot, garment);
  if (!metrics) {
    throw createCodedError(`Garment cutout produced empty image for ${garment.id || slot}`, 422, 'invalid_garment_image');
  }

  const outRgba = Buffer.allocUnsafe(N * 4);
  for (let i = 0; i < N; i++) {
    outRgba[i * 4] = rgba[i * 4];
    outRgba[i * 4 + 1] = rgba[i * 4 + 1];
    outRgba[i * 4 + 2] = rgba[i * 4 + 2];
    outRgba[i * 4 + 3] = alpha[i];
  }

  const singleTrimmedPng = await sharp(outRgba, { raw: { width: W, height: H, channels: 4 } })
    .extract(metrics.cropBox)
    .png({ compressionLevel: 5 })
    .toBuffer();

  let trimmedPng = singleTrimmedPng;
  let singleShoePng = null;

  if (slot === 'shoes' && metrics.isSingleShoe) {
    // Store single clean shoe (normalized with toe pointing RIGHT) so compositor can apply
    // realistic 3/4 perspective foreshortening & individual ankle-aligned placement!
    singleShoePng = metrics.shoeToePointsRight
      ? singleTrimmedPng
      : await sharp(singleTrimmedPng).flop().png({ compressionLevel: 5 }).toBuffer();

    // Also keep a clean default pair buffer for callers inspecting `prepared.buffer` directly
    const gapPx = Math.max(8, Math.round(metrics.trimW * 0.18));
    const pairW = metrics.trimW * 2 + gapPx;
    const pairH = metrics.trimH;
    const leftShoeBuf = await sharp(singleShoePng).flop().toBuffer();
    trimmedPng = await sharp({
      create: {
        width: pairW,
        height: pairH,
        channels: 4,
        background: { r: 0, g: 0, b: 0, alpha: 0 },
      },
    })
      .composite([
        { input: leftShoeBuf, left: 0, top: 0 },
        { input: singleShoePng, left: metrics.trimW + gapPx, top: 0 },
      ])
      .png({ compressionLevel: 5 })
      .toBuffer();
    metrics = {
      ...metrics,
      singleTrimW: metrics.trimW,
      singleTrimH: metrics.trimH,
      cropBox: { left: 0, top: 0, width: pairW, height: pairH },
      trimW: pairW,
      trimH: pairH,
      aspectRatio: pairW / Math.max(1, pairH),
    };
  }

  const prepared = {
    buffer: trimmedPng,
    ...(singleShoePng ? { singleShoeBuffer: singleShoePng } : {}),
    metrics,
    usedExistingAlpha: hasRealAlpha,
    modelHeadStripped,
    cacheHit: false,
  };

  lruSet(garmentPrepCache, uriKey, prepared, GARMENT_PREP_CACHE_MAX);
  return prepared;
  };

  if (options.bypassCache) {
    return await runPrep();
  }
  const prepPromise = runPrep();
  inFlightGarmentPrep.set(uriKey, prepPromise);
  try {
    return await prepPromise;
  } finally {
    inFlightGarmentPrep.delete(uriKey);
  }
}

// ─── Fast Scanline RGBA Contour Warping, 3/4 Shoes & Contact Shadows ─────────

function smoothArray1D(arr, radius) {
  const n = arr.length;
  if (n <= 2 || radius <= 0) return Float32Array.from(arr);
  const pass = (src) => {
    const dst = new Float32Array(n);
    let sum = 0;
    let cnt = 0;
    for (let i = 0; i <= Math.min(n - 1, radius); i++) {
      sum += src[i];
      cnt++;
    }
    for (let i = 0; i < n; i++) {
      dst[i] = sum / cnt;
      const addIdx = i + radius + 1;
      const remIdx = i - radius;
      if (addIdx < n) {
        sum += src[addIdx];
        cnt++;
      }
      if (remIdx >= 0) {
        sum -= src[remIdx];
        cnt--;
      }
    }
    return dst;
  };
  return pass(pass(arr));
}

/**
 * Fast premultiplied-alpha horizontal scanline contour warp with subtle 3D cylindrical
 * fabric studio shading. Takes ~2-4ms on a 320x400 garment in Node.js!
 */
function horizontalScanlineWarp(srcRgba, srcW, srcH, rowScales, shadingStrength = 0.045) {
  let maxScale = 1.0;
  for (let y = 0; y < srcH; y++) {
    if (rowScales[y] > maxScale) maxScale = rowScales[y];
  }
  const outW = Math.max(srcW, Math.ceil(srcW * maxScale));
  const dstRgba = Buffer.alloc(outW * srcH * 4);
  const srcCx = (srcW - 1) * 0.5;
  const dstCx = (outW - 1) * 0.5;

  for (let y = 0; y < srcH; y++) {
    const s = rowScales[y];
    const invS = 1 / Math.max(0.2, s);
    const srcRowOff = y * srcW * 4;
    const dstRowOff = y * outW * 4;

    // First find opaque span on this row for subtle 3D cylindrical studio lighting
    let minOpX = outW;
    let maxOpX = -1;

    for (let dx = 0; dx < outW; dx++) {
      const fx = srcCx + (dx - dstCx) * invS;
      if (fx < 0 || fx >= srcW - 1) continue;
      const x0 = fx | 0;
      const x1 = x0 + 1;
      const w1 = fx - x0;
      const w0 = 1 - w1;
      const i0 = srcRowOff + x0 * 4;
      const i1 = srcRowOff + x1 * 4;
      const a0 = srcRgba[i0 + 3];
      const a1 = srcRgba[i1 + 3];
      if (a0 === 0 && a1 === 0) continue;

      const a = a0 * w0 + a1 * w1;
      if (a < 1.5) continue;

      // Premultiplied alpha bilinear interpolation prevents dark/white fringe at transparent edges
      const pm0 = a0 * w0;
      const pm1 = a1 * w1;
      const invA = 1 / a;
      const dIdx = dstRowOff + dx * 4;
      dstRgba[dIdx] = clamp(Math.round((srcRgba[i0] * pm0 + srcRgba[i1] * pm1) * invA), 0, 255);
      dstRgba[dIdx + 1] = clamp(Math.round((srcRgba[i0 + 1] * pm0 + srcRgba[i1 + 1] * pm1) * invA), 0, 255);
      dstRgba[dIdx + 2] = clamp(Math.round((srcRgba[i0 + 2] * pm0 + srcRgba[i1 + 2] * pm1) * invA), 0, 255);
      dstRgba[dIdx + 3] = clamp(Math.round(a), 0, 255);

      if (a >= 32) {
        if (dx < minOpX) minOpX = dx;
        if (dx > maxOpX) maxOpX = dx;
      }
    }

    // Subtle 3D cylindrical studio shading (upper-left key light ~36%, soft edge wrap)
    if (shadingStrength > 0 && maxOpX - minOpX >= 12) {
      const span = maxOpX - minOpX;
      for (let dx = minOpX; dx <= maxOpX; dx++) {
        const dIdx = dstRowOff + dx * 4;
        if (dstRgba[dIdx + 3] < 16) continue;
        const u = (dx - minOpX) / span; // 0 = left edge, 1 = right edge
        // Peak gentle lift around u=0.35, subtle wrap shadow toward u=0 and u=1
        const centered = (u - 0.36) * 2;
        const shade = 1 + shadingStrength * (0.38 - Math.min(1.6, centered * centered));
        dstRgba[dIdx] = clamp(Math.round(dstRgba[dIdx] * shade), 0, 255);
        dstRgba[dIdx + 1] = clamp(Math.round(dstRgba[dIdx + 1] * shade), 0, 255);
        dstRgba[dIdx + 2] = clamp(Math.round(dstRgba[dIdx + 2] * shade), 0, 255);
      }
    }
  }

  return { rgba: dstRgba, width: outW, height: srcH, deltaX: Math.round((outW - srcW) / 2) };
}

/**
 * 3-Zone Piecewise Monotonic Horizontal Warp for sleeved upper garments:
 *   - Zone 1 (0 <= |u| <= coreHW): smoothly scales torso width by rowScales[y] to follow body waist/hips
 *   - Zone 2 (coreHW < |u| <= coreHW + gapW): smooth monotonic transition across underarm seam/gap
 *   - Zone 3 (|u| > coreHW + gapW): PURE RIGID LINEAR TRANSLATION by sleeveShifts[y] — sleeves stay
 *     100% straight and uniform-width (ZERO wavy spaghetti sleeves or flared bell-bottom cuffs!)
 */
function piecewiseTorsoSleeveWarp(srcRgba, srcW, srcH, rowScales, coreHalfWidths, sleeveShifts, gapW, shadingStrength = 0.042) {
  let maxExtraHalf = 0;
  for (let y = 0; y < srcH; y++) {
    const cHW = coreHalfWidths[y];
    const torsoExtra = cHW * (rowScales[y] - 1.0);
    const extra = Math.max(torsoExtra, sleeveShifts[y]);
    if (extra > maxExtraHalf) maxExtraHalf = extra;
  }
  const outW = Math.max(srcW, Math.ceil(srcW + maxExtraHalf * 2 + 2));
  const dstRgba = Buffer.alloc(outW * srcH * 4);
  const srcCx = (srcW - 1) * 0.5;
  const dstCx = (outW - 1) * 0.5;

  for (let y = 0; y < srcH; y++) {
    const s = rowScales[y];
    const cHW = coreHalfWidths[y];
    const slShift = sleeveShifts[y];
    const u1Dst = cHW * s;
    const u2Src = cHW + gapW;
    // Guarantee strict monotonicity so transition zone never folds over
    const u2Dst = Math.max(u1Dst + Math.max(1.5, gapW * 0.35), u2Src + slShift);
    const transSlopeInv = (u2Src - cHW) / Math.max(1e-4, u2Dst - u1Dst);

    const srcRowOff = y * srcW * 4;
    const dstRowOff = y * outW * 4;
    let minOpX = outW;
    let maxOpX = -1;

    for (let dx = 0; dx < outW; dx++) {
      const du = dx - dstCx;
      const absDu = Math.abs(du);
      const sign = du >= 0 ? 1 : -1;

      let absSrcU;
      if (absDu <= u1Dst) {
        absSrcU = absDu / Math.max(0.25, s);
      } else if (absDu <= u2Dst) {
        absSrcU = cHW + (absDu - u1Dst) * transSlopeInv;
      } else {
        absSrcU = u2Src + (absDu - u2Dst);
      }

      const fx = srcCx + sign * absSrcU;
      if (fx < 0 || fx >= srcW - 1) continue;
      const x0 = fx | 0;
      const x1 = x0 + 1;
      const w1 = fx - x0;
      const w0 = 1 - w1;
      const i0 = srcRowOff + x0 * 4;
      const i1 = srcRowOff + x1 * 4;
      const a0 = srcRgba[i0 + 3];
      const a1 = srcRgba[i1 + 3];
      if (a0 === 0 && a1 === 0) continue;

      const a = a0 * w0 + a1 * w1;
      if (a < 1.5) continue;

      const pm0 = a0 * w0;
      const pm1 = a1 * w1;
      const invA = 1 / a;
      const dIdx = dstRowOff + dx * 4;
      dstRgba[dIdx] = clamp(Math.round((srcRgba[i0] * pm0 + srcRgba[i1] * pm1) * invA), 0, 255);
      dstRgba[dIdx + 1] = clamp(Math.round((srcRgba[i0 + 1] * pm0 + srcRgba[i1 + 1] * pm1) * invA), 0, 255);
      dstRgba[dIdx + 2] = clamp(Math.round((srcRgba[i0 + 2] * pm0 + srcRgba[i1 + 2] * pm1) * invA), 0, 255);
      dstRgba[dIdx + 3] = clamp(Math.round(a), 0, 255);

      if (a >= 32) {
        if (dx < minOpX) minOpX = dx;
        if (dx > maxOpX) maxOpX = dx;
      }
    }

    if (shadingStrength > 0 && maxOpX - minOpX >= 12) {
      const span = maxOpX - minOpX;
      for (let dx = minOpX; dx <= maxOpX; dx++) {
        const dIdx = dstRowOff + dx * 4;
        if (dstRgba[dIdx + 3] < 16) continue;
        const u = (dx - minOpX) / span;
        const centered = (u - 0.36) * 2;
        const shade = 1 + shadingStrength * (0.38 - Math.min(1.6, centered * centered));
        dstRgba[dIdx] = clamp(Math.round(dstRgba[dIdx] * shade), 0, 255);
        dstRgba[dIdx + 1] = clamp(Math.round(dstRgba[dIdx + 1] * shade), 0, 255);
        dstRgba[dIdx + 2] = clamp(Math.round(dstRgba[dIdx + 2] * shade), 0, 255);
      }
    }
  }

  return { rgba: dstRgba, width: outW, height: srcH, deltaX: Math.round((outW - srcW) / 2) };
}

/**
 * Warp upper garments (top, layer, dress) horizontally per scanline to conform naturally to
 * the mannequin's derived shoulder/chest/waist/hip contour while keeping sleeves straight & crisp!
 */
function warpUpperGarmentRgba(srcRgba, tw, th, placementY, garment, metrics, anatomy) {
  const slot = garment.slot;
  const label = `${garment.category || ''} ${garment.subCategory || ''} ${garment.name || ''}`.toLowerCase();
  const fit = garment.fitIntent || 'regular';
  const sleeveType = metrics?.sleeves?.type || (slot === 'layer' ? 'long' : 'short');
  const isStructuredCoat = slot === 'layer' && /coat|overcoat|parka|trench|duster|hoodie/.test(label);
  const isTailoredLayer = slot === 'layer' && !isStructuredCoat;
  const isDress = slot === 'dress';

  let contourStrength;
  let minScale;
  let maxScale;
  if (isDress) {
    contourStrength = 0.80;
    minScale = 0.80;
    maxScale = 1.24;
  } else if (isStructuredCoat) {
    // Heavy coats drape cleanly over shoulders/waist/hips without spandex waist-pinching
    contourStrength = 0.44;
    minScale = 0.90;
    maxScale = 1.16;
  } else if (isTailoredLayer) {
    contourStrength = fit === 'slim' ? 0.66 : 0.58;
    minScale = 0.84;
    maxScale = 1.18;
  } else {
    contourStrength = fit === 'compression' || fit === 'slim' ? 0.84 : fit === 'relaxed' || fit === 'oversized' ? 0.58 : 0.74;
    minScale = 0.80;
    maxScale = 1.24;
  }

  const a = anatomy.anatomical;
  const refHalfW = Math.max(24, a.chestHalfW);
  const rawScales = new Float32Array(th);

  // Determine torso-core boundary vs sleeve zone per row
  const srcCx = tw * 0.5;
  const defaultCoreHW =
    sleeveType === 'long'
      ? tw * clamp(metrics.coreWidthFrac * 0.5, 0.25, 0.31)
      : sleeveType === 'short'
        ? tw * 0.36
        : tw * 0.50;
  const rowCoreHalfW = new Float32Array(th);

  for (let y = 0; y < th; y++) {
    const rowOff = y * tw * 4;
    const segs = [];
    let inSeg = false;
    let sStart = 0;
    for (let x = 0; x < tw; x++) {
      const op = srcRgba[rowOff + x * 4 + 3] >= 48;
      if (op && !inSeg) {
        inSeg = true;
        sStart = x;
      } else if (!op && inSeg) {
        inSeg = false;
        segs.push({ start: sStart, end: x - 1, width: x - sStart });
      }
    }
    if (inSeg) segs.push({ start: sStart, end: tw - 1, width: tw - sStart });

    if (sleeveType === 'long') {
      // If 3+ segments (left sleeve, torso, right sleeve), use exact central torso half-width
      const wideSegs = segs.filter((s) => s.width >= Math.max(4, tw * 0.04));
      if (wideSegs.length >= 3) {
        const cSeg = wideSegs.reduce((b, s) =>
          Math.abs((s.start + s.end) * 0.5 - srcCx) < Math.abs((b.start + b.end) * 0.5 - srcCx) ? s : b
        );
        rowCoreHalfW[y] = clamp(cSeg.width * 0.5, tw * 0.20, tw * 0.34);
      } else {
        rowCoreHalfW[y] = defaultCoreHW;
      }
    } else if (sleeveType === 'short') {
      // Below short-sleeve exit (t > 0.50), entire row is pure torso!
      const t = y / Math.max(1, th - 1);
      rowCoreHalfW[y] = t > 0.50 ? tw * 0.50 : defaultCoreHW;
    } else {
      rowCoreHalfW[y] = tw * 0.50;
    }
  }
  const smoothCoreHW = smoothArray1D(rowCoreHalfW, Math.max(6, Math.round(th * 0.04)));

  // For structured heavy coats, prevent deep hourglass waist cave-in: bridge softly between chest & hip
  const coatMinTorsoHalf = isStructuredCoat ? Math.max(a.waistHalfW, Math.min(a.chestHalfW, a.hipHalfW) * 0.88) : 0;

  for (let y = 0; y < th; y++) {
    const canvasY = placementY + y;
    if (canvasY <= a.shoulderY + 6) {
      rawScales[y] = 1.0;
      continue;
    }

    let bodyHalfW = anatomy.sampleTorsoHalfWidth(canvasY);
    if (isStructuredCoat && canvasY >= a.chestY && canvasY <= a.hipY) {
      bodyHalfW = Math.max(bodyHalfW, coatMinTorsoHalf);
    }
    const bodyRel = bodyHalfW / refHalfW;
    const shoulderBlend = smoothstep(a.shoulderY + 6, a.chestY + 14, canvasY);
    const dressSkirtRelease = isDress && canvasY > a.hipY ? 1 - 0.55 * smoothstep(a.hipY, a.kneeY, canvasY) : 1.0;
    const effectiveBodyRel =
      isStructuredCoat && canvasY > a.hipY
        ? lerp(bodyRel, Math.max(bodyRel, a.hipHalfW / refHalfW), smoothstep(a.hipY, a.hipY + 55, canvasY))
        : bodyRel;

    const sx = 1.0 + contourStrength * shoulderBlend * dressSkirtRelease * (effectiveBodyRel - 1.0);
    rawScales[y] = clamp(sx, minScale, maxScale);
  }

  // For untucked long-sleeve tops (e.g. sweaters/knits over trousers), ensure torso core covers waist & upper hips
  // cleanly so trousers underneath NEVER bulge out past the sweater waist/hem!
  if (sleeveType === 'long' && slot === 'top' && garment.tuckPolicy !== 'tucked') {
    for (let y = Math.floor(th * 0.42); y < th; y++) {
      const canvasY = placementY + y;
      const neededCoreHalfW = anatomy.sampleTorsoHalfWidth(canvasY) * 1.13;
      const coverScale = clamp(neededCoreHalfW / Math.max(18, smoothCoreHW[y]), 1.0, 1.34);
      if (coverScale > rawScales[y]) rawScales[y] = coverScale;
    }
  }

  const rowScales = smoothArray1D(rawScales, Math.max(8, Math.round(th * 0.055)));

  // Use rigid straight-sleeve piecewise warp for sleeved garments so sleeves NEVER bend wavy!
  if (sleeveType === 'long') {
    const shRow = clamp(Math.round(a.shoulderY - placementY), 0, Math.floor(th * 0.25));
    const hipRow = clamp(Math.round(a.hipY - placementY), Math.floor(th * 0.55), th - 1);
    let maxOutwardShift = 0;
    for (let y = shRow; y < th; y++) {
      const shift = smoothCoreHW[y] * (rowScales[y] - 1.0);
      if (shift > maxOutwardShift) maxOutwardShift = shift;
    }

    // Purely straight linear ramp for sleeve horizontal translation from shoulder to hip/cuff!
    const sleeveShifts = new Float32Array(th);
    for (let y = 0; y < th; y++) {
      if (y <= shRow) {
        sleeveShifts[y] = 0;
      } else {
        const tLin = clamp((y - shRow) / Math.max(1, hipRow - shRow), 0, 1.08);
        const linearShift = maxOutwardShift * 0.96 * tLin;
        // Also ensure monotonicity if a row slightly exceeds linear line
        const rowNeeded = Math.max(0, smoothCoreHW[y] * (rowScales[y] - 1.0));
        sleeveShifts[y] = Math.max(linearShift, rowNeeded);
      }
    }
    const gapW = Math.max(4, tw * 0.035);
    const warped = piecewiseTorsoSleeveWarp(srcRgba, tw, th, rowScales, smoothCoreHW, sleeveShifts, gapW, 0.042);

    let warpedCuffs = null;
    if (metrics?.sleeves?.leftCuff && metrics?.sleeves?.rightCuff) {
      const mapCuff = (cuff, isLeft) => {
        const cy = clamp(Math.round(cuff.yFrac * (th - 1)), 0, th - 1);
        const origU = cuff.xFrac * tw - (tw - 1) * 0.5;
        const absU = Math.abs(origU);
        const sign = origU >= 0 ? 1 : -1;
        const cHW = smoothCoreHW[cy];
        const u1Dst = cHW * rowScales[cy];
        const u2Src = cHW + gapW;
        const u2Dst = Math.max(u1Dst + Math.max(1.5, gapW * 0.35), u2Src + sleeveShifts[cy]);
        let dstU;
        if (absU <= cHW) dstU = absU * rowScales[cy];
        else if (absU <= u2Src) dstU = lerp(u1Dst, u2Dst, (absU - cHW) / Math.max(1e-4, gapW));
        else dstU = u2Dst + (absU - u2Src);

        // Adjust cuff exit angle slightly if sleeve translated straight outward over wider hips
        const extraOutDeg = Math.atan2(maxOutwardShift * 0.96, Math.max(40, hipRow - shRow)) * (180 / Math.PI);
        const baseAngle = cuff.angleDeg || 0;
        const adjAngle = clamp(baseAngle + (isLeft ? extraOutDeg * 0.55 : -extraOutDeg * 0.55), -26, 26);

        return {
          x: (warped.width - 1) * 0.5 + sign * dstU,
          y: cy,
          width: cuff.widthFrac * tw, // Sleeve width stays 100% preserved!
          angleDeg: round1(adjAngle),
        };
      };
      warpedCuffs = {
        left: mapCuff(metrics.sleeves.leftCuff, true),
        right: mapCuff(metrics.sleeves.rightCuff, false),
      };
    }

    return { ...warped, rowScales, warpedCuffs };
  }

  // Short-sleeve / sleeveless garments:
  // 1. Gently hug wide 45° flat-lay short sleeves inward around the deltoids/upper arms (no paper-airplane wings!)
  if (sleeveType === 'short') {
    const maxArmSpanHalf = a.shoulderHalfW + anatomy.armUpperR * 2.05;
    for (let y = 0; y < Math.floor(th * 0.50); y++) {
      const rowOff = y * tw * 4;
      let first = -1;
      let last = -1;
      for (let x = 0; x < tw; x++) {
        if (srcRgba[rowOff + x * 4 + 3] >= 48) {
          if (first < 0) first = x;
          last = x;
        }
      }
      if (last > first) {
        const curHalfW = (last - first + 1) * 0.5;
        if (curHalfW > maxArmSpanHalf) {
          const hugScale = clamp(maxArmSpanHalf / curHalfW, 0.72, 1.0);
          rawScales[y] = Math.min(rawScales[y], hugScale);
        }
      }
    }
  }
  // 2. Ensure untucked short-sleeve hems cover trousers cleanly at waist/hips!
  if (garment.tuckPolicy !== 'tucked' && slot === 'top') {
    for (let y = Math.floor(th * 0.50); y < th; y++) {
      const rowOff = y * tw * 4;
      let first = -1;
      let last = -1;
      for (let x = 0; x < tw; x++) {
        if (srcRgba[rowOff + x * 4 + 3] >= 48) {
          if (first < 0) first = x;
          last = x;
        }
      }
      if (last > first) {
        const curHalfW = (last - first + 1) * 0.5;
        const neededHalfW = anatomy.sampleTorsoHalfWidth(placementY + y) * 1.16;
        const coverScale = clamp(neededHalfW / Math.max(20, curHalfW), 1.0, 1.32);
        if (coverScale > rawScales[y]) rawScales[y] = coverScale;
      }
    }
  }
  const finalShortScales = smoothArray1D(rawScales, Math.max(8, Math.round(th * 0.055)));
  const warped = horizontalScanlineWarp(srcRgba, tw, th, finalShortScales, 0.042);
  return { ...warped, rowScales: finalShortScales, warpedCuffs: null };
}

/**
 * Warp bottom garments (trousers, jeans, shorts, skirts) horizontally per scanline to conform
 * smoothly to the mannequin's derived waist, hip curve, thigh width, and natural leg taper!
 */
function warpBottomGarmentRgba(srcRgba, tw, th, placementY, garment, metrics, anatomy) {
  const label = `${garment.category || ''} ${garment.subCategory || ''} ${garment.name || ''}`.toLowerCase();
  const isSkirt = /skirt/.test(label);
  const ease = FIT_INTENT_EASE[garment.fitIntent || 'regular'] || 1.04;
  const a = anatomy.anatomical;

  // Measure unwarped garment outer half-width per row
  const garmentHalfW = new Float32Array(th);
  for (let y = 0; y < th; y++) {
    const rowOff = y * tw * 4;
    let first = -1;
    let last = -1;
    for (let x = 0; x < tw; x++) {
      if (srcRgba[rowOff + x * 4 + 3] >= 48) {
        if (first < 0) first = x;
        last = x;
      }
    }
    garmentHalfW[y] = last > first ? (last - first + 1) * 0.5 : tw * 0.38;
  }
  const smoothGarmentHW = smoothArray1D(garmentHalfW, Math.max(6, Math.round(th * 0.03)));
  const rawScales = new Float32Array(th);

  // Compute waist & hip reference ease
  const skirtHipRow = clamp(Math.round(a.hipY - placementY), 0, th - 1);
  let skirtHipScale = 1.0;

  for (let y = 0; y < th; y++) {
    const canvasY = placementY + y;
    const bodyOuterHW = anatomy.sampleLowerBodyOuterHalfWidth(canvasY);
    const curGarmentHW = Math.max(16, smoothGarmentHW[y]);

    // Zone-specific tailoring ease (snug tailored waistband — never bulging wider than waist into torso!)
    let zoneEase;
    if (canvasY <= a.waistY + 14) {
      zoneEase = 1.02 * Math.min(ease, 1.05);
    } else if (canvasY <= a.hipY + 18) {
      zoneEase = lerp(1.02 * Math.min(ease, 1.05), 1.09 * ease, smoothstep(a.waistY + 14, a.hipY + 18, canvasY));
    } else if (canvasY <= a.kneeY) {
      zoneEase = lerp(1.09, 1.15, smoothstep(a.hipY + 18, a.kneeY, canvasY)) * ease;
    } else {
      zoneEase = lerp(1.15, 1.22, smoothstep(a.kneeY, a.ankleY, canvasY)) * ease;
    }

    // Blend between full body-hugging target and trouser's own drape (strongest at waist/hip/thigh!)
    const targetHW = bodyOuterHW * zoneEase;
    const rawRatio = targetHW / curGarmentHW;
    const strength =
      canvasY <= a.hipY + 24
        ? 0.86
        : isSkirt
          ? 0.35
          : lerp(0.84, 0.58, smoothstep(a.hipY + 24, a.ankleY, canvasY));

    let sx = 1.0 + strength * (rawRatio - 1.0);
    if (y === skirtHipRow) skirtHipScale = sx;
    if (isSkirt && canvasY > a.hipY + 12) {
      // Preserve skirt's natural A-line / straight drape scaled to the wearer's hip fullness
      sx = lerp(sx, skirtHipScale, smoothstep(a.hipY + 12, a.kneeY, canvasY));
    }
    rawScales[y] = clamp(sx, 0.74, 1.38);
  }

  const rowScales = smoothArray1D(rawScales, Math.max(12, Math.round(th * 0.072)));
  const warped = horizontalScanlineWarp(srcRgba, tw, th, rowScales, 0.038);

  // Compute exact post-warp trouser leg channels (mid-leg AND ankle hem) for legs & footwear!
  let warpedTrouserLegs = null;
  if (metrics?.legChannels) {
    const lc = metrics.legChannels;
    const midRow = clamp(Math.round(th * 0.65), 0, th - 1);
    const hemRow = clamp(Math.round(th * 0.92), 0, th - 1);
    const sMid = rowScales[midRow];
    const sHem = rowScales[hemRow];
    const wCx = (warped.width - 1) * 0.5;
    const sCx = (tw - 1) * 0.5;

    warpedTrouserLegs = {
      leftOffsetX: wCx + (lc.leftCenterFrac * tw - sCx) * sMid,
      rightOffsetX: wCx + (lc.rightCenterFrac * tw - sCx) * sMid,
      halfW: lc.legHalfWidthFrac * tw * sMid,
      hemLeftOffsetX: wCx + ((lc.hemLeftCenterFrac ?? lc.leftCenterFrac) * tw - sCx) * sHem,
      hemRightOffsetX: wCx + ((lc.hemRightCenterFrac ?? lc.rightCenterFrac) * tw - sCx) * sHem,
      hemHalfW: (lc.hemHalfWidthFrac ?? lc.legHalfWidthFrac) * tw * sHem,
    };
  }

  return { ...warped, rowScales, warpedTrouserLegs };
}

/**
 * Transform a side-profile catalog shoe (toe pointing RIGHT) into a natural front-3/4 standing
 * shoe using non-linear horizontal foreshortening (keeps ankle collar round while shortening the
 * flat side vamp) + subtle forward-grounding vertical shear (toe drops slightly closer to viewer).
 */
function transformSingleShoeToThreeQuarter(srcRgba, srcW, srcH, targetW, targetH) {
  const shearPx = Math.max(3, Math.round(targetH * 0.14));
  const outW = Math.max(16, Math.round(targetW));
  const outH = Math.max(16, Math.round(targetH));
  const bodyH = Math.max(10, outH - shearPx);
  const dstRgba = Buffer.alloc(outW * outH * 4);

  for (let dy = 0; dy < outH; dy++) {
    for (let dx = 0; dx < outW; dx++) {
      const u = dx / Math.max(1, outW - 1); // 0 = inner heel, 1 = outer toe
      // Non-linear 3/4 foreshortening: heel/ankle collar stays fuller, long flat toebox foreshortens
      const srcU = clamp(Math.pow(u, 1.12), 0, 1);
      // Forward-standing ground perspective: heel sits slightly higher (further back), toe sits lower (closer)
      const yShift = shearPx * Math.pow(u, 1.18);
      const sy = ((dy - yShift) / Math.max(1, bodyH - 1)) * (srcH - 1);
      const sx = srcU * (srcW - 1);

      if (sx < 0 || sx >= srcW - 1 || sy < 0 || sy >= srcH - 1) continue;
      const x0 = sx | 0;
      const y0 = sy | 0;
      const wx = sx - x0;
      const wy = sy - y0;

      const idx00 = (y0 * srcW + x0) * 4;
      const idx10 = idx00 + 4;
      const idx01 = idx00 + srcW * 4;
      const idx11 = idx01 + 4;

      const w00 = (1 - wx) * (1 - wy);
      const w10 = wx * (1 - wy);
      const w01 = (1 - wx) * wy;
      const w11 = wx * wy;

      const a =
        srcRgba[idx00 + 3] * w00 +
        srcRgba[idx10 + 3] * w10 +
        srcRgba[idx01 + 3] * w01 +
        srcRgba[idx11 + 3] * w11;
      if (a < 2) continue;

      const pm00 = srcRgba[idx00 + 3] * w00;
      const pm10 = srcRgba[idx10 + 3] * w10;
      const pm01 = srcRgba[idx01 + 3] * w01;
      const pm11 = srcRgba[idx11 + 3] * w11;
      const invA = 1 / a;

      // Gentle 3D shading on toe/heel wrap
      const shoeShade = 1 + 0.04 * (0.3 - (u - 0.35) * (u - 0.35));
      const dIdx = (dy * outW + dx) * 4;
      dstRgba[dIdx] = clamp(Math.round(((srcRgba[idx00] * pm00 + srcRgba[idx10] * pm10 + srcRgba[idx01] * pm01 + srcRgba[idx11] * pm11) * invA) * shoeShade), 0, 255);
      dstRgba[dIdx + 1] = clamp(Math.round(((srcRgba[idx00 + 1] * pm00 + srcRgba[idx10 + 1] * pm10 + srcRgba[idx01 + 1] * pm01 + srcRgba[idx11 + 1] * pm11) * invA) * shoeShade), 0, 255);
      dstRgba[dIdx + 2] = clamp(Math.round(((srcRgba[idx00 + 2] * pm00 + srcRgba[idx10 + 2] * pm10 + srcRgba[idx01 + 2] * pm01 + srcRgba[idx11 + 2] * pm11) * invA) * shoeShade), 0, 255);
      dstRgba[dIdx + 3] = clamp(Math.round(a), 0, 255);
    }
  }

  return { rgba: dstRgba, width: outW, height: outH };
}

/**
 * Generate a fast, subtle, silhouette-accurate contact shadow RGBA buffer directly from a
 * garment's alpha channel (separable 2-pass box blur, ~1.5ms).
 */
async function buildSilhouetteContactShadow(srcRgba, w, h, opacity = 0.18, blurRadius = 6) {
  const pad = blurRadius + 2;
  const outW = w + pad * 2;
  const outH = h + pad * 2;
  const tmp = new Float32Array(outW * outH);
  const blurred = new Float32Array(outW * outH);

  // Horizontal box blur of alpha channel
  const diam = blurRadius * 2 + 1;
  const invD = 1 / diam;
  for (let y = 0; y < h; y++) {
    const srcRow = y * w * 4;
    const dstRow = (y + pad) * outW;
    let sum = 0;
    for (let x = -blurRadius; x <= blurRadius; x++) {
      const sx = x - pad;
      if (sx >= 0 && sx < w) sum += srcRgba[srcRow + sx * 4 + 3];
    }
    for (let x = 0; x < outW; x++) {
      tmp[dstRow + x] = sum * invD;
      const addX = x + blurRadius + 1 - pad;
      const remX = x - blurRadius - pad;
      if (addX >= 0 && addX < w) sum += srcRgba[srcRow + addX * 4 + 3];
      if (remX >= 0 && remX < w) sum -= srcRgba[srcRow + remX * 4 + 3];
    }
  }

  // Vertical box blur
  for (let x = 0; x < outW; x++) {
    let sum = 0;
    for (let y = 0; y <= Math.min(outH - 1, blurRadius); y++) {
      sum += tmp[y * outW + x];
    }
    for (let y = 0; y < outH; y++) {
      blurred[y * outW + x] = sum * invD;
      const addY = y + blurRadius + 1;
      const remY = y - blurRadius;
      if (addY < outH) sum += tmp[addY * outW + x];
      if (remY >= 0) sum -= tmp[remY * outW + x];
    }
  }

  // Warm studio shadow charcoal (26, 22, 18) with subtle opacity — return RAW RGBA directly (zero PNG encode!)
  const outRgba = Buffer.allocUnsafe(outW * outH * 4);
  for (let i = 0; i < outW * outH; i++) {
    const a = clamp(Math.round(blurred[i] * opacity), 0, 255);
    outRgba[i * 4] = 26;
    outRgba[i * 4 + 1] = 22;
    outRgba[i * 4 + 2] = 18;
    outRgba[i * 4 + 3] = a;
  }

  return { rgba: outRgba, width: outW, height: outH, pad };
}

function cropRawRgba(srcRgba, srcW, left, top, width, height) {
  if (left === 0 && top === 0 && width === srcW && srcRgba.length === width * height * 4) {
    return srcRgba;
  }
  const dst = Buffer.allocUnsafe(width * height * 4);
  const rowBytes = width * 4;
  for (let y = 0; y < height; y++) {
    const srcStart = ((top + y) * srcW + left) * 4;
    srcRgba.copy(dst, y * rowBytes, srcStart, srcStart + rowBytes);
  }
  return dst;
}

function flopRawRgba(srcRgba, w, h) {
  const dst = Buffer.allocUnsafe(w * h * 4);
  for (let y = 0; y < h; y++) {
    const rowOff = y * w * 4;
    for (let x = 0; x < w; x++) {
      const sIdx = rowOff + x * 4;
      const dIdx = rowOff + (w - 1 - x) * 4;
      dst[dIdx] = srcRgba[sIdx];
      dst[dIdx + 1] = srcRgba[sIdx + 1];
      dst[dIdx + 2] = srcRgba[sIdx + 2];
      dst[dIdx + 3] = srcRgba[sIdx + 3];
    }
  }
  return dst;
}

function buildShoeFloorShadowSvg(w, h, leftCx, rightCx, floorY, shoeW) {
  const rx = round1(shoeW * 0.54);
  const ry = round1(clamp(shoeW * 0.11, 5, 11));
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">
  <defs>
    <radialGradient id="shFloor" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#171410" stop-opacity="0.34"/>
      <stop offset="65%" stop-color="#171410" stop-opacity="0.14"/>
      <stop offset="100%" stop-color="#171410" stop-opacity="0"/>
    </radialGradient>
  </defs>
  <ellipse cx="${round1(leftCx)}" cy="${round1(floorY)}" rx="${rx}" ry="${ry}" fill="url(#shFloor)"/>
  <ellipse cx="${round1(rightCx)}" cy="${round1(floorY)}" rx="${rx}" ry="${ry}" fill="url(#shFloor)"/>
</svg>`;
}

// ─── Anatomical Placement & Layering Rules ───────────────────────────────────

export function computeGarmentPlacement(garment, metrics, spec, width = DEFAULT_WIDTH, height = DEFAULT_HEIGHT, options = {}) {
  const slot = garment.slot;
  const lm = spec?.landmarks || {};
  const props = spec?.proportions || {};
  const ease = FIT_INTENT_EASE[garment.fitIntent || 'regular'] || 1.04;

  const anatomy = computeMannequinAnatomy(spec, width, height);
  const {
    crown,
    chin,
    neckBase,
    rawLSh: lSh,
    rawRSh: rSh,
    lWaist,
    rWaist,
    lHip,
    rHip,
    pelvis,
    lElb,
    rElb,
    lKnee,
    lAnk,
    rAnk,
    lFoot,
    rFoot,
    shoulderSpan,
    torsoCx,
  } = anatomy;

  const waistSpan = Math.max(54, rWaist.x - lWaist.x);
  const hipSpan = Math.max(70, rHip.x - lHip.x);
  const shoulderCenterY = (lSh.y + rSh.y) / 2;
  const waistY = (lWaist.y + rWaist.y) / 2;
  const tiltDeg = clamp(Number(props.shoulderTiltDeg) || 0, -25, 25);

  const zoneConf = spec?.confidence?.perZone || {};
  const clippedBy = [];

  if (slot === 'shoes') {
    const legAlign = options.trouserLegs;
    const leftAnkX = legAlign?.hemLeftCenterX ?? legAlign?.leftCenterX ?? lAnk.x;
    const rightAnkX = legAlign?.hemRightCenterX ?? legAlign?.rightCenterX ?? rAnk.x;
    const legHemW = legAlign?.hemHalfW ? legAlign.hemHalfW * 2 : Math.max(36, anatomy.ankleHalfW * 2.5);
    const hemY = legAlign?.hemY ?? Math.min(lAnk.y, rAnk.y) + 12;

    if (metrics.isSingleShoe) {
      // Compact 3/4 front-standing shoe dimensions proportional to ankle/trouser hem width
      const singleShoeW = clamp(Math.round(legHemW * 1.48), Math.round(width * 0.088), Math.round(width * 0.138));
      const singleShoeH = clamp(Math.round(singleShoeW * 0.56), Math.round(height * 0.038), Math.round(height * 0.068));

      // Anchor each shoe's ankle collar (~34% from heel) directly under the corresponding ankle/hem center
      const leftShoeRightX = Math.round(leftAnkX + singleShoeW * 0.34);
      const leftShoeLeftX = Math.max(0, leftShoeRightX - singleShoeW);
      const rightShoeLeftX = Math.min(width - singleShoeW, Math.round(rightAnkX - singleShoeW * 0.34));
      const rightShoeRightX = Math.min(width, rightShoeLeftX + singleShoeW);

      const pairX = clamp(Math.min(leftShoeLeftX, rightShoeLeftX), 0, Math.max(0, width - 40));
      const pairRight = clamp(Math.max(leftShoeLeftX + singleShoeW, rightShoeRightX), pairX + 40, width);
      const targetW = clamp(pairRight - pairX, 40, width - pairX);

      // Overlap top ~30% of shoe collar cleanly under trouser hem, with sole grounded at footFloorY
      const soleY = clamp(Math.max(lFoot.y, rFoot.y) + 4, hemY + Math.round(singleShoeH * 0.52), height - 4);
      const y = clamp(Math.round(soleY - singleShoeH), 0, Math.max(0, height - singleShoeH));

      return {
        garmentId: garment.id,
        slot,
        zIndex: 1,
        targetBox: { x: pairX, y, width: targetW, height: singleShoeH },
        scaleX: round3(targetW / Math.max(1, metrics.trimW)),
        scaleY: round3(singleShoeH / Math.max(1, metrics.trimH)),
        rotationDeg: 0,
        anchorConfidence: zoneConf.legs || 'medium',
        _shoeMeta: {
          singleShoeW,
          singleShoeH,
          leftShoeX: leftShoeLeftX,
          rightShoeX: rightShoeLeftX,
          y,
          soleY,
        },
      };
    }

    // Already a front-facing pair photo
    const stanceW = Math.max(64, rightAnkX - leftAnkX + legHemW * 1.65);
    const targetW = clamp(Math.round(stanceW), Math.round(width * 0.14), Math.round(width * 0.40));
    const ankleToFloor = Math.max(36, Math.max(lFoot.y, rFoot.y) - Math.min(lAnk.y, rAnk.y) + 18);
    const targetH = clamp(Math.round(Math.max(ankleToFloor, targetW / Math.max(0.8, metrics.aspectRatio))), 40, 128);
    const x = clamp(Math.round((leftAnkX + rightAnkX) / 2 - targetW / 2), 0, Math.max(0, width - targetW));
    const y = clamp(Math.round(Math.max(lFoot.y, rFoot.y) - targetH + 6), 0, Math.max(0, height - targetH));

    return {
      garmentId: garment.id,
      slot,
      zIndex: 1,
      targetBox: { x, y, width: targetW, height: targetH },
      scaleX: round3(targetW / Math.max(1, metrics.trimW)),
      scaleY: round3(targetH / Math.max(1, metrics.trimH)),
      rotationDeg: 0,
      anchorConfidence: zoneConf.legs || 'medium',
    };
  }

  if (slot === 'bottom') {
    const label = `${garment.category || ''} ${garment.subCategory || ''} ${garment.name || ''}`;
    const isSkirt = /skirt/i.test(label);
    const isShorts = /\bshorts?\b/i.test(label);
    const desiredWaistW = Math.max(waistSpan * 1.08, hipSpan * 0.96) * ease;
    const targetW = clamp(
      Math.round(desiredWaistW / Math.max(0.48, metrics.waistWidthFrac)),
      Math.round(width * 0.16),
      Math.round(width * 0.68)
    );
    const topY = clamp(Math.round(waistY - 6), 0, height - 80);
    const bottomTargetY = isShorts
      ? Math.round(lerp(pelvis.y, lKnee.y, 0.56))
      : isSkirt
        ? Math.round(lKnee.y + 18)
        : Math.round(Math.min(lAnk.y, rAnk.y) + 18);
    const targetH = clamp(bottomTargetY - topY, Math.round(height * 0.15), Math.max(1, height - topY - 12));
    const x = clamp(Math.round(pelvis.x - targetW / 2), 0, Math.max(0, width - targetW));
    const y = clamp(topY, 0, Math.max(0, height - targetH));

    return {
      garmentId: garment.id,
      slot,
      zIndex: options.tuckedTopPresent ? 3 : 2,
      targetBox: { x, y, width: targetW, height: targetH },
      scaleX: round3(targetW / Math.max(1, metrics.trimW)),
      scaleY: round3(targetH / Math.max(1, metrics.trimH)),
      rotationDeg: 0,
      anchorConfidence: zoneConf.waistHips || 'medium',
    };
  }

  if (slot === 'top' || slot === 'layer' || slot === 'dress') {
    const isLayer = slot === 'layer';
    const isDress = slot === 'dress';
    const layerEase = isLayer ? 1.11 : 1.0;
    const sleeveType = metrics?.sleeves?.type || (isLayer ? 'long' : 'short');

    const chestPx = Math.max(shoulderSpan * 0.88, anatomy.anatomical.chestHalfW * 2);
    const hipCoverPx =
      !isLayer && garment.tuckPolicy !== 'tucked' ? Math.max(waistSpan * 1.14, hipSpan * 1.05) : 0;
    const desiredTorsoW =
      Math.max(shoulderSpan * 1.04, chestPx * 1.08, hipCoverPx) * Math.max(ease, hipCoverPx > 0 ? 1.03 : ease) * layerEase;
    const coreDivisor = clamp(metrics.coreWidthFrac, 0.44, 0.92);

    const hasLongSleeves = sleeveType === 'long';
    const effectiveCoreDivisor = hasLongSleeves
      ? clamp(Math.min(coreDivisor, 0.74), 0.56, 0.74)
      : sleeveType === 'short'
        ? clamp(coreDivisor, 0.54, 0.76)
        : clamp(coreDivisor, 0.78, 0.95);

    const armUpperR = anatomy.armUpperR;
    const mannequinArmOuterSpan = Math.max(shoulderSpan + armUpperR * 1.65, rElb.x - lElb.x + armUpperR * 0.9);
    const minSleeveCoverageW = hasLongSleeves
      ? Math.round(Math.max(shoulderSpan * 1.22, mannequinArmOuterSpan * (isLayer ? 1.05 : 1.01)))
      : Math.round(shoulderSpan * (sleeveType === 'short' ? 1.16 : 1.04));

    const label = `${garment.category || ''} ${garment.subCategory || ''} ${garment.name || ''}`;
    const isLongCoat = isLayer && /coat|trench|overcoat|parka|duster/i.test(label);

    let hemY;
    if (isDress) {
      const midiOrMaxi = metrics.aspectRatio < 0.58 || /maxi|long|gown/i.test(label);
      hemY = midiOrMaxi ? Math.round(lAnk.y - 20) : Math.round(lKnee.y + 12);
    } else if (isLayer) {
      hemY = isLongCoat
        ? Math.round(lKnee.y + 22)
        : Math.round(pelvis.y + height * 0.068);
    } else if (garment.tuckPolicy === 'tucked' && options.hasBottom) {
      hemY = Math.round(waistY + 24);
      clippedBy.push('bottom_waist_tuck');
    } else {
      hemY = Math.round(pelvis.y + height * 0.032);
    }

    // Collar-safe vertical anchoring: NEVER collide coat/parka/blazer collars with chin/head!
    const neckLen = Math.max(14, neckBase.y - chin.y);
    const minChinSafeTopY = Math.round(chin.y + Math.max(7, neckLen * 0.28));

    const estTopY = Math.max(minChinSafeTopY, Math.round(neckBase.y - 10));
    const estH = clamp(hemY - estTopY, Math.round(height * 0.13), Math.max(1, height - estTopY - 12));
    const maxBalancedW = Math.round(estH * Math.max(0.42, metrics.aspectRatio) * 1.85);
    const shortSleeveMaxW =
      sleeveType === 'short'
        ? Math.round(Math.max(shoulderSpan * 1.38, hipCoverPx * 1.25))
        : Math.round(width * 0.88);
    const rawTargetW = Math.max(Math.round(desiredTorsoW / effectiveCoreDivisor), minSleeveCoverageW);
    const minReqW = Math.min(Math.round(width * 0.88), Math.round(shoulderSpan * 1.04));
    const targetW = clamp(
      Math.min(rawTargetW, Math.max(minReqW, maxBalancedW), Math.max(minReqW, shortSleeveMaxW)),
      minReqW,
      Math.round(width * 0.88)
    );

    const provisionalH = Math.round(targetW / Math.max(0.35, metrics.aspectRatio));
    const shoulderSeamFrac = clamp(metrics.shoulderSeamTopFrac ?? 0.035, 0.01, 0.16);
    const shoulderOffsetPx = Math.round(Math.min(estH, provisionalH) * shoulderSeamFrac);
    const targetShoulderTopY = Math.min(lSh.y, rSh.y) - (isLayer ? 5 : 2);
    const desiredTopY = Math.round(targetShoulderTopY - shoulderOffsetPx);

    // Strictly enforce chin clearance while keeping neckline anchored at neckBase/clavicle
    const topY = clamp(
      desiredTopY,
      minChinSafeTopY,
      Math.max(minChinSafeTopY, Math.round(Math.min(shoulderCenterY, neckBase.y + 4)))
    );

    const targetH = clamp(hemY - topY, Math.round(height * 0.12), Math.max(1, height - topY - 12));
    const x = clamp(Math.round(torsoCx - targetW / 2), 0, Math.max(0, width - targetW));
    const y = clamp(topY, 0, Math.max(0, height - targetH));

    const zIndex = isLayer ? 4 : garment.tuckPolicy === 'tucked' && options.hasBottom ? 2 : 3;

    return {
      garmentId: garment.id,
      slot,
      zIndex,
      targetBox: { x, y, width: targetW, height: targetH },
      scaleX: round3(targetW / Math.max(1, metrics.trimW)),
      scaleY: round3(targetH / Math.max(1, metrics.trimH)),
      rotationDeg: Math.abs(tiltDeg) >= 3.5 ? round1(clamp(tiltDeg * 0.55, -3.5, 3.5)) : 0,
      ...(clippedBy.length ? { clippedBy } : {}),
      anchorConfidence: zoneConf.shoulders || 'medium',
    };
  }

  // Accessory: hat / scarf / belt / bag (all clamped strictly within [0..width, 0..height])
  const label = `${garment.category || ''} ${garment.subCategory || ''} ${garment.name || ''}`.toLowerCase();
  let targetW;
  let targetH;
  let x;
  let y;

  if (/hat|cap|beanie/.test(label)) {
    targetW = clamp(Math.round(shoulderSpan * 0.48), Math.min(70, width), Math.min(180, width));
    targetH = clamp(Math.round(targetW / Math.max(0.5, metrics.aspectRatio)), Math.min(45, height), Math.min(130, height));
    x = clamp(Math.round(crown.x - targetW / 2), 0, Math.max(0, width - targetW));
    y = clamp(Math.round(crown.y - targetH * 0.45), 0, Math.max(0, height - targetH));
  } else if (/scarf/.test(label)) {
    targetW = clamp(Math.round(shoulderSpan * 0.65), Math.min(90, width), Math.min(220, width));
    targetH = clamp(Math.round(targetW / Math.max(0.5, metrics.aspectRatio)), Math.min(60, height), Math.min(180, height));
    x = clamp(Math.round(neckBase.x - targetW / 2), 0, Math.max(0, width - targetW));
    y = clamp(Math.round(neckBase.y - 10), 0, Math.max(0, height - targetH));
  } else if (/belt/.test(label)) {
    targetW = clamp(Math.round(waistSpan * 1.12), Math.min(90, width), Math.min(240, width));
    targetH = clamp(Math.round(targetW / Math.max(1.5, metrics.aspectRatio)), Math.min(20, height), Math.min(56, height));
    x = clamp(Math.round(pelvis.x - targetW / 2), 0, Math.max(0, width - targetW));
    y = clamp(Math.round(waistY - targetH / 2), 0, Math.max(0, height - targetH));
  } else {
    targetW = clamp(Math.round(shoulderSpan * 0.46), Math.min(72, width), Math.min(180, width));
    targetH = clamp(Math.round(targetW / Math.max(0.4, metrics.aspectRatio)), Math.min(72, height), Math.min(220, height));
    x = clamp(Math.round(rHip.x + 12), 0, Math.max(0, width - targetW));
    y = clamp(Math.round(pelvis.y - targetH * 0.25), 0, Math.max(0, height - targetH));
  }

  return {
    garmentId: garment.id,
    slot,
    zIndex: 5,
    targetBox: { x, y, width: targetW, height: targetH },
    scaleX: round3(targetW / Math.max(1, metrics.trimW)),
    scaleY: round3(targetH / Math.max(1, metrics.trimH)),
    rotationDeg: 0,
    anchorConfidence: zoneConf.torso || 'medium',
  };
}

// ─── Main Multi-Item Composite Entry Point ───────────────────────────────────

export async function renderMultiGarmentTryOn(request, options = {}) {
  const t0 = Date.now();
  const spec = request?.mannequinSpec;
  if (!spec || spec.schemaVersion !== 'mannequin-spec/v1') {
    throw createCodedError('Valid mannequinSpec (mannequin-spec/v1) is required', 400, 'invalid_spec');
  }

  const rawGarments = request?.garments;
  if (!Array.isArray(rawGarments) || rawGarments.length < 1 || rawGarments.length > 6) {
    throw createCodedError('garments must be an array of 1..6 items', 400, 'invalid_garments');
  }

  const width = clamp(Math.round(request.outputWidth || spec.canvasWidth || DEFAULT_WIDTH), 256, 1024);
  const height = clamp(Math.round(request.outputHeight || spec.canvasHeight || DEFAULT_HEIGHT), 256, 1365);

  // Deduplicate non-accessory slots (keep latest per slot)
  const deduped = [];
  const seenSlots = new Map();
  const warnings = [];

  for (const g of rawGarments) {
    if (!g || typeof g !== 'object' || !VALID_SLOTS.has(g.slot) || !g.imageUri) {
      throw createCodedError(`Invalid garment entry: ${g?.id || 'unknown'}`, 400, 'invalid_garment');
    }
    if (g.slot === 'accessory') {
      deduped.push(g);
    } else if (seenSlots.has(g.slot)) {
      warnings.push(`duplicate_slot_replaced:${g.slot}`);
      deduped[seenSlots.get(g.slot)] = g;
    } else {
      seenSlots.set(g.slot, deduped.length);
      deduped.push(g);
    }
  }

  // If dress is provided with top/bottom, drop top/bottom cleanly
  const hasDress = deduped.some((g) => g.slot === 'dress');
  const activeGarments = hasDress
    ? deduped.filter((g) => {
        if (g.slot === 'top' || g.slot === 'bottom') {
          warnings.push(`dress_replaced_slot:${g.slot}`);
          return false;
        }
        return true;
      })
    : deduped;

  const hasBottom = activeGarments.some((g) => g.slot === 'bottom');
  const hasInnerTop = activeGarments.some((g) => g.slot === 'top');
  const tuckedTopPresent = activeGarments.some((g) => g.slot === 'top' && g.tuckPolicy === 'tucked');

  // Coalesce simultaneous in-flight identical render requests to prevent redundant CPU/zlib contention
  const renderCoalesceKey = crypto
    .createHash('sha256')
    .update(
      JSON.stringify({
        spec: {
          id: spec.id,
          derivedAt: spec.derivedAt,
          bodyType: spec.bodyType,
          genderPresentation: spec.genderPresentation,
          proportions: spec.proportions,
          landmarks: spec.landmarks,
          appearance: spec.appearance,
        },
        width,
        height,
        includePlacements: request.includePlacements !== false,
        garments: activeGarments.map((g) => ({
          id: g.id,
          slot: g.slot,
          imageUri: typeof g.imageUri === 'string' ? crypto.createHash('sha256').update(g.imageUri).digest('hex').slice(0, 16) : '',
          fitIntent: g.fitIntent || 'regular',
          tuckPolicy: g.tuckPolicy || 'auto',
          category: g.category || '',
          subCategory: g.subCategory || '',
          name: g.name || '',
        })),
      })
    )
    .digest('hex');

  if (inFlightRender.has(renderCoalesceKey)) {
    const shared = await inFlightRender.get(renderCoalesceKey);
    const { _buf, ...publicRes } = shared;
    return {
      ...publicRes,
      ...(options.includeBuffer ? { buffer: _buf } : {}),
    };
  }

  const executeRender = async () => {

  // 1. Prepare all garment cutouts in parallel
  const tPrep0 = Date.now();
  const prepResults = await Promise.all(activeGarments.map((g) => prepareGarmentCutout(g, options)));
  const garmentPrepElapsed = Date.now() - tPrep0;
  let garmentCacheHits = 0;

  const anatomy = computeMannequinAnatomy(spec, width, height);

  // 2. Compute non-shoe placements first so warped bottom trouser hem guides exact shoe alignment
  const preItems = activeGarments.map((g, i) => {
    const prep = prepResults[i];
    if (prep.cacheHit) garmentCacheHits++;
    if (prep.modelHeadStripped) warnings.push(`model_head_sanitized:${g.id}`);
    const placement =
      g.slot === 'shoes'
        ? null
        : computeGarmentPlacement(g, prep.metrics, spec, width, height, {
            hasBottom,
            tuckedTopPresent,
          });
    return { garment: g, prep, placement };
  });

  // Determine arm mode & upper-body envelope from outermost upper garment (layer -> dress -> top)
  const outerUpperItem =
    preItems.find((i) => i.garment.slot === 'layer') ||
    preItems.find((i) => i.garment.slot === 'dress') ||
    preItems.find((i) => i.garment.slot === 'top');

  // Check if ANY worn upper garment has long sleeves (if so, hide bare upper arms & render cuff hands!)
  const longSleeveItem =
    [preItems.find((i) => i.garment.slot === 'layer'), preItems.find((i) => i.garment.slot === 'dress'), preItems.find((i) => i.garment.slot === 'top')]
      .filter(Boolean)
      .find((item) => item.prep?.metrics?.sleeves?.type === 'long') || null;

  const shortSleeveItem =
    !longSleeveItem &&
    outerUpperItem?.prep?.metrics?.sleeves?.type === 'short'
      ? outerUpperItem
      : null;

  const armMode = longSleeveItem ? 'cuff_hands_only' : 'full';

  let upperBodyEnvelope = null;
  if (outerUpperItem && outerUpperItem.prep?.metrics?.sleeves?.type !== 'sleeveless') {
    const uBox = outerUpperItem.placement.targetBox;
    const seamFrac = clamp(outerUpperItem.prep?.metrics?.shoulderSeamTopFrac ?? 0.04, 0.015, 0.14);
    upperBodyEnvelope = {
      shoulderTopY: uBox.y + uBox.height * seamFrac + 18,
      innerLeftX: uBox.x + uBox.width * 0.26,
      innerRightX: uBox.x + uBox.width * 0.74,
    };
  }

  let shortSleeveGuide = null;
  if (shortSleeveItem?.prep?.metrics?.sleeves?.leftCuff && shortSleeveItem?.prep?.metrics?.sleeves?.rightCuff) {
    const uBox = shortSleeveItem.placement.targetBox;
    const sl = shortSleeveItem.prep.metrics.sleeves;
    shortSleeveGuide = {
      leftX: uBox.x + sl.leftCuff.xFrac * uBox.width,
      rightX: uBox.x + sl.rightCuff.xFrac * uBox.width,
    };
  }

  // 3. Process & contour-warp garments in parallel BEFORE finalizing base & shoes (so warped trouser hem aligns legs & shoes!)
  const tComp0 = Date.now();
  const layerItem = preItems.find((i) => i.garment.slot === 'layer') || null;
  const layerPlacement = layerItem?.placement || null;

  const preparedLayersMap = new Map();
  let warpedTrouserLegs = null;
  let cuffHandsList = null;

  await Promise.all(
    preItems
      .filter((item) => item.garment.slot !== 'shoes')
      .map(async (item) => {
        const { garment, prep, placement } = item;
        let { x, y, width: tw, height: th } = placement.targetBox;
        let activeW = tw;
        let activeH = th;

        // Resize to raw RGBA for fast scanline contour warping + clean clipping
        const resized = await sharp(prep.buffer)
          .resize(tw, th, { fit: 'fill', kernel: sharp.kernel.lanczos3 })
          .ensureAlpha()
          .raw()
          .toBuffer({ resolveWithObject: true });

        let curRgba = resized.data;
        activeW = resized.info.width;
        activeH = resized.info.height;

        // Body-fitted horizontal scanline contour warping!
        let itemCuffs = null;
        if (garment.slot === 'top' || garment.slot === 'layer' || garment.slot === 'dress') {
          const warped = warpUpperGarmentRgba(curRgba, activeW, activeH, y, garment, prep.metrics, anatomy);
          curRgba = warped.rgba;
          x = clamp(x - warped.deltaX, 0, Math.max(0, width - warped.width));
          activeW = Math.min(warped.width, width - x);
          if (activeW < warped.width) {
            // Crop cleanly if warped garment reached canvas edge
            const cropped = Buffer.allocUnsafe(activeW * activeH * 4);
            const srcXOff = Math.floor((warped.width - activeW) / 2);
            for (let row = 0; row < activeH; row++) {
              curRgba.copy(cropped, row * activeW * 4, (row * warped.width + srcXOff) * 4, (row * warped.width + srcXOff + activeW) * 4);
            }
            curRgba = cropped;
            if (warped.warpedCuffs) {
              warped.warpedCuffs.left.x -= srcXOff;
              warped.warpedCuffs.right.x -= srcXOff;
            }
          }
          itemCuffs = warped.warpedCuffs;

          // If this is an open V-neck blazer/suit jacket worn over an inner top, reveal inner shirt cleanly!
          if (garment.slot === 'layer' && hasInnerTop && prep.metrics?.blazerVOpening) {
            applyBlazerVOpeningCutout(curRgba, activeW, activeH, prep.metrics.blazerVOpening);
          }
        } else if (garment.slot === 'bottom') {
          const warped = warpBottomGarmentRgba(curRgba, activeW, activeH, y, garment, prep.metrics, anatomy);
          curRgba = warped.rgba;
          x = clamp(x - warped.deltaX, 0, Math.max(0, width - warped.width));
          activeW = Math.min(warped.width, width - x);
          let srcXOff = 0;
          if (activeW < warped.width) {
            srcXOff = Math.floor((warped.width - activeW) / 2);
            const cropped = Buffer.allocUnsafe(activeW * activeH * 4);
            for (let row = 0; row < activeH; row++) {
              curRgba.copy(cropped, row * activeW * 4, (row * warped.width + srcXOff) * 4, (row * warped.width + srcXOff + activeW) * 4);
            }
            curRgba = cropped;
          }
          if (warped.warpedTrouserLegs) {
            const wt = warped.warpedTrouserLegs;
            warpedTrouserLegs = {
              leftCenterX: x + wt.leftOffsetX - srcXOff,
              rightCenterX: x + wt.rightOffsetX - srcXOff,
              halfW: wt.halfW,
              hemLeftCenterX: x + wt.hemLeftOffsetX - srcXOff,
              hemRightCenterX: x + wt.hemRightOffsetX - srcXOff,
              hemHalfW: wt.hemHalfW,
              hemY: y + activeH,
            };
          }
        }

        // Convert warped RGBA to sharp pipeline for optional subtle tilt rotation & waist/layer clipping
        let img = sharp(curRgba, { raw: { width: activeW, height: activeH, channels: 4 } });

        if (Math.abs(placement.rotationDeg) >= 2.5) {
          const rotMeta = await img
            .rotate(placement.rotationDeg, { background: { r: 0, g: 0, b: 0, alpha: 0 } })
            .ensureAlpha()
            .raw()
            .toBuffer({ resolveWithObject: true });
          const dx = Math.round((rotMeta.info.width - activeW) / 2);
          const dy = Math.round((rotMeta.info.height - activeH) / 2);
          x = clamp(x - dx, 0, Math.max(0, width - rotMeta.info.width));
          y = clamp(y - dy, 0, Math.max(0, height - rotMeta.info.height));
          const nextW = Math.min(rotMeta.info.width, width - x);
          const nextH = Math.min(rotMeta.info.height, height - y);
          if (itemCuffs) {
            // Adjust cuff coordinates for subtle rotation around center
            const rad = (placement.rotationDeg * Math.PI) / 180;
            const cosR = Math.cos(rad);
            const sinR = Math.sin(rad);
            const ocx = activeW * 0.5;
            const ocy = activeH * 0.5;
            const ncx = rotMeta.info.width * 0.5;
            const ncy = rotMeta.info.height * 0.5;
            for (const side of ['left', 'right']) {
              const rx = itemCuffs[side].x - ocx;
              const ry = itemCuffs[side].y - ocy;
              itemCuffs[side].x = ncx + rx * cosR - ry * sinR;
              itemCuffs[side].y = ncy + rx * sinR + ry * cosR;
              itemCuffs[side].angleDeg = round1((itemCuffs[side].angleDeg || 0) + placement.rotationDeg);
            }
          }
          activeW = nextW;
          activeH = nextH;
          img = sharp(rotMeta.data, { raw: { width: rotMeta.info.width, height: rotMeta.info.height, channels: 4 } })
            .extract({ left: 0, top: 0, width: activeW, height: activeH });
        }

        // If tucked under bottom waistband, cleanly clip lower margin below waist
        if (placement.clippedBy?.includes('bottom_waist_tuck')) {
          const waistPx = Math.round(anatomy.anatomical.waistY);
          const maxBottom = clamp(waistPx + 16, y + 40, y + activeH);
          const clippedH = clamp(maxBottom - y, 30, activeH);
          if (clippedH < activeH) {
            img = img.extract({ left: 0, top: 0, width: activeW, height: clippedH });
            activeH = clippedH;
          }
        }

        // If inner `top` is worn under an outer `layer`, contain inner top cleanly inside the outer
        // layer's torso envelope while preserving collar & chest inside open V-neck blazers!
        if (garment.slot === 'top' && layerPlacement) {
          const lBox = layerPlacement.targetBox;
          const layerHasV = Boolean(layerItem?.prep?.metrics?.blazerVOpening);
          const layerSeamFrac = clamp(layerItem?.prep?.metrics?.shoulderSeamTopFrac ?? 0.05, 0.03, 0.16);
          const sideFrac = layerHasV ? 0.30 : 0.36;
          const innerLeft = Math.max(x, Math.round(lBox.x + lBox.width * sideFrac));
          const innerRight = Math.min(x + activeW, Math.round(lBox.x + lBox.width * (1 - sideFrac)));
          const innerTop = Math.max(
            y,
            Math.round(lBox.y + (layerHasV ? 4 : Math.max(10, lBox.height * layerSeamFrac + 8)))
          );
          const innerW = innerRight - innerLeft;
          const innerH = y + activeH - innerTop;
          if (innerW > 20 && innerH > 20 && (innerW < activeW || innerTop > y)) {
            img = img.extract({
              left: innerLeft - x,
              top: innerTop - y,
              width: innerW,
              height: innerH,
            });
            x = innerLeft;
            y = innerTop;
            activeW = innerW;
            activeH = innerH;
            placement.clippedBy = [...(placement.clippedBy || []), 'outer_layer_envelope'];
          }
        }

        // Extract final RGBA once and pass RAW RGBA directly to sharp.composite (zero intermediate PNG encodes!)
        const finalRaw = await img.ensureAlpha().raw().toBuffer({ resolveWithObject: true });
        activeW = finalRaw.info.width;
        activeH = finalRaw.info.height;

        // Build subtle silhouette-accurate contact shadow directly in raw RGBA
        let shadowLayer = null;
        if (garment.slot === 'layer' || garment.slot === 'top' || garment.slot === 'dress' || garment.slot === 'bottom') {
          const shOpacity =
            garment.slot === 'layer' ? 0.21 : garment.slot === 'top' || garment.slot === 'dress' ? 0.16 : 0.14;
          const shBlur = garment.slot === 'layer' ? 7 : 5;
          const shDx = garment.slot === 'layer' ? 2 : 1;
          const shDy = garment.slot === 'layer' ? 5 : 4;
          const sh = await buildSilhouetteContactShadow(finalRaw.data, activeW, activeH, shOpacity, shBlur);
          const shLeft = x - sh.pad + shDx;
          const shTop = y - sh.pad + shDy;
          // Crop shadow strictly to canvas bounds [0..width, 0..height]
          const cropL = Math.max(0, -shLeft);
          const cropT = Math.max(0, -shTop);
          const dstL = Math.max(0, shLeft);
          const dstT = Math.max(0, shTop);
          const cropW = Math.min(sh.width - cropL, width - dstL);
          const cropH = Math.min(sh.height - cropT, height - dstT);
          if (cropW > 4 && cropH > 4) {
            const clippedShadowRgba = cropRawRgba(sh.rgba, sh.width, cropL, cropT, cropW, cropH);
            shadowLayer = {
              input: clippedShadowRgba,
              raw: { width: cropW, height: cropH, channels: 4 },
              left: dstL,
              top: dstT,
            };
          }
        }

        // Record cuff-emerging hand positions for the outermost long-sleeve garment!
        if (item === longSleeveItem && itemCuffs) {
          cuffHandsList = [
            {
              side: 'left',
              x: clamp(x + itemCuffs.left.x, 24, width - 24),
              y: clamp(y + itemCuffs.left.y - 2, 40, height - 60),
              cuffWidth: itemCuffs.left.width,
              angleDeg: itemCuffs.left.angleDeg,
            },
            {
              side: 'right',
              x: clamp(x + itemCuffs.right.x, 24, width - 24),
              y: clamp(y + itemCuffs.right.y - 2, 40, height - 60),
              cuffWidth: itemCuffs.right.width,
              angleDeg: itemCuffs.right.angleDeg,
            },
          ];
        }

        preparedLayersMap.set(item, {
          shadowLayer,
          garmentLayer: {
            input: finalRaw.data,
            raw: { width: activeW, height: activeH, channels: 4 },
            left: x,
            top: y,
          },
        });
      })
  );

  // 4. Compute shoes placement aligned directly to post-warp trouser hem (or bare ankles) & build 3/4 perspective shoes
  const shoeItem = preItems.find((i) => i.garment.slot === 'shoes');
  if (shoeItem) {
    const placement = computeGarmentPlacement(shoeItem.garment, shoeItem.prep.metrics, spec, width, height, {
      hasBottom,
      tuckedTopPresent,
      trouserLegs: warpedTrouserLegs,
    });
    shoeItem.placement = placement;

    if (shoeItem.prep.metrics.isSingleShoe && shoeItem.prep.singleShoeBuffer && placement._shoeMeta) {
      const sm = placement._shoeMeta;
      const rawSingle = await sharp(shoeItem.prep.singleShoeBuffer)
        .ensureAlpha()
        .raw()
        .toBuffer({ resolveWithObject: true });

      const right34 = transformSingleShoeToThreeQuarter(
        rawSingle.data,
        rawSingle.info.width,
        rawSingle.info.height,
        sm.singleShoeW,
        sm.singleShoeH
      );
      const left34Rgba = flopRawRgba(right34.rgba, right34.width, right34.height);

      const shoeFloorSvg = buildShoeFloorShadowSvg(
        width,
        height,
        sm.leftShoeX + sm.singleShoeW * 0.5,
        sm.rightShoeX + sm.singleShoeW * 0.5,
        Math.min(height - 4, sm.soleY - 1),
        sm.singleShoeW
      );

      preparedLayersMap.set(shoeItem, {
        shadowLayer: { input: Buffer.from(shoeFloorSvg), left: 0, top: 0 },
        extraLayers: [
          {
            input: left34Rgba,
            raw: { width: right34.width, height: right34.height, channels: 4 },
            left: clamp(sm.leftShoeX, 0, Math.max(0, width - right34.width)),
            top: sm.y,
          },
          {
            input: right34.rgba,
            raw: { width: right34.width, height: right34.height, channels: 4 },
            left: clamp(sm.rightShoeX, 0, Math.max(0, width - right34.width)),
            top: sm.y,
          },
        ],
      });
      delete placement._shoeMeta;
    } else {
      const { x, y, width: tw, height: th } = placement.targetBox;
      const shoeRaw = await sharp(shoeItem.prep.buffer)
        .resize(tw, th, { fit: 'fill', kernel: sharp.kernel.lanczos3 })
        .ensureAlpha()
        .raw()
        .toBuffer({ resolveWithObject: true });
      preparedLayersMap.set(shoeItem, {
        shadowLayer: null,
        garmentLayer: {
          input: shoeRaw.data,
          raw: { width: shoeRaw.info.width, height: shoeRaw.info.height, channels: 4 },
          left: x,
          top: y,
        },
      });
    }
  }

  // 5. Render (or retrieve cached) sculpted studio mannequin base + optional cuff-emerging hands
  const tMannequin0 = Date.now();
  const baseResRaw = await getOrRenderMannequinBase(spec, width, height, {
    armMode,
    trouserLegs: warpedTrouserLegs,
    upperBodyEnvelope,
    shortSleeveGuide,
  });
  const baseRes = { ...baseResRaw, elapsed: Date.now() - tMannequin0 };

  let cuffHandsBuf = null;
  if (cuffHandsList && cuffHandsList.length > 0) {
    cuffHandsBuf = Buffer.from(renderCuffHandsSvg(spec, width, height, cuffHandsList));
  }

  // 6. Stable z-order sort (shoes=1 -> bottom/tucked_top=2 -> top/dress/waistband=3 -> layer=4 -> accessory=5)
  const slotTieBreaker = { shoes: 0, top: 1, bottom: 2, dress: 3, layer: 4, accessory: 5 };
  preItems.sort((a, b) => {
    if (a.placement.zIndex !== b.placement.zIndex) {
      return a.placement.zIndex - b.placement.zIndex;
    }
    return (slotTieBreaker[a.garment.slot] ?? 9) - (slotTieBreaker[b.garment.slot] ?? 9);
  });

  // 7. Assemble composite layers in strict anatomical z-order (cuff hands sit cleanly right behind the sleeved garment!)
  const compositeLayers = [];
  for (const item of preItems) {
    const rendered = preparedLayersMap.get(item);
    if (!rendered) continue;
    // Place sculpted cuff hands immediately UNDER the long-sleeve garment so cuffs overlap wrists naturally
    if (cuffHandsBuf && item === longSleeveItem) {
      compositeLayers.push({ input: cuffHandsBuf, left: 0, top: 0 });
      cuffHandsBuf = null;
    }
    if (rendered.shadowLayer) compositeLayers.push(rendered.shadowLayer);
    if (rendered.extraLayers) {
      for (const el of rendered.extraLayers) compositeLayers.push(el);
    } else if (rendered.garmentLayer) {
      compositeLayers.push(rendered.garmentLayer);
    }
  }

  const finalPng = await sharp(baseRes.buffer)
    .composite(compositeLayers)
    .png({ compressionLevel: 2 })
    .toBuffer();

  const compositeElapsed = Date.now() - tComp0;
  const totalElapsed = Date.now() - t0;

  return {
    success: true,
    resultImage: `data:image/png;base64,${finalPng.toString('base64')}`,
    _buf: finalPng,
    mannequinId: spec.id,
    width,
    height,
    zOrder: preItems.map((i) => i.garment.slot),
    placements: request.includePlacements === false ? [] : preItems.map((i) => i.placement),
    diagnostics: {
      cacheHits: {
        mannequin: baseRes.cacheHit,
        garments: garmentCacheHits,
      },
      timingsMs: {
        mannequinRender: baseRes.elapsed,
        garmentPrep: garmentPrepElapsed,
        composite: compositeElapsed,
        total: totalElapsed,
      },
      warnings,
    },
  };
  };

  const renderPromise = executeRender();
  inFlightRender.set(renderCoalesceKey, renderPromise);
  try {
    const res = await renderPromise;
    const { _buf, ...publicRes } = res;
    return {
      ...publicRes,
      ...(options.includeBuffer ? { buffer: _buf } : {}),
    };
  } finally {
    inFlightRender.delete(renderCoalesceKey);
  }
}

export function clearRendererCaches() {
  mannequinBaseCache.clear();
  garmentPrepCache.clear();
  inFlightMannequinBase.clear();
  inFlightGarmentPrep.clear();
  inFlightRender.clear();
}

export function getRendererCacheStats() {
  return {
    mannequinBase: { size: mannequinBaseCache.size, maxSize: MANNEQUIN_BASE_CACHE_MAX },
    garmentPrep: { size: garmentPrepCache.size, maxSize: GARMENT_PREP_CACHE_MAX },
  };
}
