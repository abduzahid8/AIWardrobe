import ort from 'onnxruntime-node';
import sharp from 'sharp';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const BUNDLED_MODEL_DIR = path.resolve(__dirname, '../models');
const MODEL_DOWNLOAD_TIMEOUT_MS = 20_000;

sharp.cache(false);
sharp.concurrency(1);

const GARMENT_CLASSES = new Set([1, 3, 4, 5, 6, 7, 8, 9, 10, 16, 17]);
const MAX_INPUT_PIXELS = 25_000_000;
const MAX_PROCESS_DIM = 2048;
const MAX_OUTPUT_BYTES = 3_800_000;

export const MODELS = {
  rmbg: {
    filename: 'model_quantized.onnx',
    url: 'https://huggingface.co/briaai/RMBG-1.4/resolve/main/onnx/model_quantized.onnx',
    minBytes: 35_000_000,
  },
  segformer: {
    filename: 'segformer_clothes_q8.onnx',
    url: 'https://huggingface.co/Xenova/segformer_b2_clothes/resolve/main/onnx/model_quantized.onnx',
    minBytes: 20_000_000,
  },
};

const ONNX_SESSION_OPTIONS = {
  executionProviders: ['cpu'],
  graphOptimizationLevel: 'all',
  enableCpuMemArena: false,
  enableMemPattern: false,
  intraOpNumThreads: 2,
  interOpNumThreads: 1,
  executionMode: 'sequential',
};

let rmbgSession = null;
let rmbgInitPromise = null;
let segSession = null;
let segInitPromise = null;

async function findExistingModelFile(dir, filename, minBytes) {
  const candidate = path.join(dir, filename);
  try {
    const stat = await fs.promises.stat(candidate);
    if (stat.isFile() && stat.size >= minBytes) {
      return candidate;
    }
  } catch {
    // Not cached in this directory.
  }
  return null;
}

async function ensureModelFile(modelDir, { filename, url, minBytes }) {
  const explicitDir = (process.env.ENHANCE_MODEL_DIR || '').trim();
  const searchDirs = explicitDir
    ? [modelDir, BUNDLED_MODEL_DIR]
    : [BUNDLED_MODEL_DIR, modelDir];

  for (const dir of new Set(searchDirs)) {
    const existing = await findExistingModelFile(dir, filename, minBytes);
    if (existing) return existing;
  }

  const target = path.join(modelDir, filename);
  await fs.promises.mkdir(modelDir, { recursive: true });
  const tmpPath = `${target}.tmp-${process.pid}-${Date.now()}`;
  try {
    const response = await fetch(url, {
      redirect: 'follow',
      signal: AbortSignal.timeout(MODEL_DOWNLOAD_TIMEOUT_MS),
    });
    if (!response.ok) {
      throw new Error(`Model download failed (${filename}): HTTP ${response.status}`);
    }
    const bytes = Buffer.from(await response.arrayBuffer());
    if (bytes.length < minBytes) {
      throw new Error(`Model download smaller than expected (${filename}: ${bytes.length})`);
    }
    await fs.promises.writeFile(tmpPath, bytes);
    await fs.promises.rename(tmpPath, target);
    return target;
  } catch (err) {
    await fs.promises.rm(tmpPath, { force: true }).catch(() => undefined);
    throw err;
  }
}

async function getRmbgSession() {
  if (rmbgSession) return rmbgSession;
  if (!rmbgInitPromise) {
    rmbgInitPromise = (async () => {
      const modelDir = (process.env.ENHANCE_MODEL_DIR || '').trim() || '/tmp/aiw-enhance-models';
      const modelPath = await ensureModelFile(modelDir, MODELS.rmbg);
      rmbgSession = await ort.InferenceSession.create(modelPath, ONNX_SESSION_OPTIONS);
      return rmbgSession;
    })().catch((err) => {
      rmbgInitPromise = null;
      throw err;
    });
  }
  return rmbgInitPromise;
}

async function getSegformerSession() {
  if (segSession) return segSession;
  if (!segInitPromise) {
    segInitPromise = (async () => {
      const modelDir = (process.env.ENHANCE_MODEL_DIR || '').trim() || '/tmp/aiw-enhance-models';
      const modelPath = await ensureModelFile(modelDir, MODELS.segformer);
      segSession = await ort.InferenceSession.create(modelPath, ONNX_SESSION_OPTIONS);
      return segSession;
    })().catch((err) => {
      segInitPromise = null;
      throw err;
    });
  }
  return segInitPromise;
}

function boxSum(src, W, H, r) {
  const integ = new Float64Array((W + 1) * (H + 1));
  const stride = W + 1;
  for (let y = 0; y < H; y++) {
    let rowSum = 0;
    const srcRow = y * W;
    const prevRow = y * stride;
    const curRow = (y + 1) * stride;
    for (let x = 0; x < W; x++) {
      rowSum += src[srcRow + x];
      integ[curRow + x + 1] = integ[prevRow + x + 1] + rowSum;
    }
  }
  const out = new Float32Array(W * H);
  for (let y = 0; y < H; y++) {
    const y0 = Math.max(0, y - r);
    const y1 = Math.min(H - 1, y + r) + 1;
    const row0 = y0 * stride;
    const row1 = y1 * stride;
    const outRow = y * W;
    for (let x = 0; x < W; x++) {
      const x0 = Math.max(0, x - r);
      const x1 = Math.min(W - 1, x + r) + 1;
      out[outRow + x] =
        integ[row1 + x1] - integ[row0 + x1] - integ[row1 + x0] + integ[row0 + x0];
    }
  }
  return out;
}

function maskedGuidedFilter(I, P, mask, W, H, r, eps) {
  const N = W * H;
  const wSum = boxSum(mask, W, H, r);
  const mI = new Float32Array(N);
  const mP = new Float32Array(N);
  const mII = new Float32Array(N);
  const mIP = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    const m = mask[i];
    if (m > 0) {
      const iv = I[i];
      const pv = P[i];
      mI[i] = m * iv;
      mP[i] = m * pv;
      mII[i] = m * iv * iv;
      mIP[i] = m * iv * pv;
    }
  }
  const sumI = boxSum(mI, W, H, r);
  const sumP = boxSum(mP, W, H, r);
  const sumII = boxSum(mII, W, H, r);
  const sumIP = boxSum(mIP, W, H, r);
  const a = new Float32Array(N);
  const b = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    const w = wSum[i];
    if (w > 1e-4) {
      const meanI = sumI[i] / w;
      const meanP = sumP[i] / w;
      const varI = Math.max(0, sumII[i] / w - meanI * meanI);
      const covIP = sumIP[i] / w - meanI * meanP;
      const ai = covIP / (varI + eps);
      a[i] = ai;
      b[i] = meanP - ai * meanI;
    }
  }
  const ma = new Float32Array(N);
  const mb = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    ma[i] = mask[i] * a[i];
    mb[i] = mask[i] * b[i];
  }
  const sumA = boxSum(ma, W, H, r);
  const sumB = boxSum(mb, W, H, r);
  const q = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    q[i] = wSum[i] > 1e-4 ? (sumA[i] / wSum[i]) * I[i] + sumB[i] / wSum[i] : P[i];
  }
  return q;
}

function rgbGuidedFilter(rgba, P, W, H, r, eps) {
  const N = W * H;
  const R = new Float32Array(N);
  const G = new Float32Array(N);
  const B = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    R[i] = rgba[i * 4] / 255;
    G[i] = rgba[i * 4 + 1] / 255;
    B[i] = rgba[i * 4 + 2] / 255;
  }
  const ones = new Float32Array(N).fill(1);
  const count = boxSum(ones, W, H, r);
  const meanR = boxSum(R, W, H, r);
  const meanG = boxSum(G, W, H, r);
  const meanB = boxSum(B, W, H, r);
  const meanP = boxSum(P, W, H, r);
  for (let i = 0; i < N; i++) {
    const c = count[i];
    meanR[i] /= c;
    meanG[i] /= c;
    meanB[i] /= c;
    meanP[i] /= c;
  }
  const prod = (u, v) => {
    const o = new Float32Array(N);
    for (let i = 0; i < N; i++) o[i] = u[i] * v[i];
    return boxSum(o, W, H, r);
  };
  const mRR = prod(R, R);
  const mRG = prod(R, G);
  const mRB = prod(R, B);
  const mGG = prod(G, G);
  const mGB = prod(G, B);
  const mBB = prod(B, B);
  const mRP = prod(R, P);
  const mGP = prod(G, P);
  const mBP = prod(B, P);
  const aR = new Float32Array(N);
  const aG = new Float32Array(N);
  const aB = new Float32Array(N);
  const b = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    const c = count[i];
    const r0 = meanR[i];
    const g0 = meanG[i];
    const b0 = meanB[i];
    const p0 = meanP[i];
    const sRR = mRR[i] / c - r0 * r0 + eps;
    const sRG = mRG[i] / c - r0 * g0;
    const sRB = mRB[i] / c - r0 * b0;
    const sGG = mGG[i] / c - g0 * g0 + eps;
    const sGB = mGB[i] / c - g0 * b0;
    const sBB = mBB[i] / c - b0 * b0 + eps;
    const cR = mRP[i] / c - r0 * p0;
    const cG = mGP[i] / c - g0 * p0;
    const cB = mBP[i] / c - b0 * p0;
    const cof00 = sGG * sBB - sGB * sGB;
    const cof01 = -(sRG * sBB - sGB * sRB);
    const cof02 = sRG * sGB - sGG * sRB;
    const cof11 = sRR * sBB - sRB * sRB;
    const cof12 = -(sRR * sGB - sRG * sRB);
    const cof22 = sRR * sGG - sRG * sRG;
    const det = sRR * cof00 + sRG * cof01 + sRB * cof02;
    const invDet = det > 1e-12 ? 1 / det : 0;
    aR[i] = (cof00 * cR + cof01 * cG + cof02 * cB) * invDet;
    aG[i] = (cof01 * cR + cof11 * cG + cof12 * cB) * invDet;
    aB[i] = (cof02 * cR + cof12 * cG + cof22 * cB) * invDet;
    b[i] = p0 - aR[i] * r0 - aG[i] * g0 - aB[i] * b0;
  }
  const maR = boxSum(aR, W, H, r);
  const maG = boxSum(aG, W, H, r);
  const maB = boxSum(aB, W, H, r);
  const mb = boxSum(b, W, H, r);
  const out = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    out[i] = Math.max(
      0,
      Math.min(1, (maR[i] * R[i] + maG[i] * G[i] + maB[i] * B[i] + mb[i]) / count[i]),
    );
  }
  return out;
}

function bilinearResizeFloat(src, sw, sh, dw, dh) {
  const out = new Float32Array(dw * dh);
  for (let y = 0; y < dh; y++) {
    const sy = ((y + 0.5) * sh) / dh - 0.5;
    const y0 = Math.max(0, Math.min(sh - 1, Math.floor(sy)));
    const y1 = Math.min(sh - 1, y0 + 1);
    const fy = Math.max(0, sy - y0);
    const row0 = y0 * sw;
    const row1 = y1 * sw;
    for (let x = 0; x < dw; x++) {
      const sx = ((x + 0.5) * sw) / dw - 0.5;
      const x0 = Math.max(0, Math.min(sw - 1, Math.floor(sx)));
      const x1 = Math.min(sw - 1, x0 + 1);
      const fx = Math.max(0, sx - x0);
      const v0 = src[row0 + x0] + (src[row0 + x1] - src[row0 + x0]) * fx;
      const v1 = src[row1 + x0] + (src[row1 + x1] - src[row1 + x0]) * fx;
      out[y * dw + x] = v0 + (v1 - v0) * fy;
    }
  }
  return out;
}

function srgbToLin(c) {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}
function linToSrgb(c) {
  const x = Math.max(0, Math.min(1, c));
  return x <= 0.0031308 ? 12.92 * x : 1.055 * Math.pow(x, 1 / 2.4) - 0.055;
}
function labF(t) {
  return t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116;
}
function labFInv(t) {
  const t3 = t * t * t;
  return t3 > 0.008856 ? t3 : (t - 16 / 116) / 7.787;
}
function rgbToLab(r, g, b) {
  const rl = srgbToLin(r / 255);
  const gl = srgbToLin(g / 255);
  const bl = srgbToLin(b / 255);
  const X = (0.4124564 * rl + 0.3575761 * gl + 0.1804375 * bl) / 0.95047;
  const Y = 0.2126729 * rl + 0.7151522 * gl + 0.072175 * bl;
  const Z = (0.0193339 * rl + 0.119192 * gl + 0.9503041 * bl) / 1.08883;
  const fx = labF(X);
  const fy = labF(Y);
  const fz = labF(Z);
  return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
}
function labToRgb(L, a, b) {
  const fy = (L + 16) / 116;
  const fx = a / 500 + fy;
  const fz = fy - b / 200;
  const X = 0.95047 * labFInv(fx);
  const Y = labFInv(fy);
  const Z = 1.08883 * labFInv(fz);
  return [
    Math.round(linToSrgb(3.2404542 * X - 1.5371385 * Y - 0.4985314 * Z) * 255),
    Math.round(linToSrgb(-0.969266 * X + 1.8760108 * Y + 0.041556 * Z) * 255),
    Math.round(linToSrgb(0.0556434 * X - 0.2040259 * Y + 1.0572252 * Z) * 255),
  ];
}

function refineMaskWithLocalColorAffinity(rgba, coarseProb, W, H, bandRadius = 20) {
  const N = W * H;
  const L = new Float32Array(N);
  const A = new Float32Array(N);
  const B = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    const [l, a, b] = rgbToLab(rgba[i * 4], rgba[i * 4 + 1], rgba[i * 4 + 2]);
    L[i] = l;
    A[i] = a;
    B[i] = b;
  }

  const fgW = new Float32Array(N);
  const bgW = new Float32Array(N);
  const fgL = new Float32Array(N);
  const fgA = new Float32Array(N);
  const fgB = new Float32Array(N);
  const bgL = new Float32Array(N);
  const bgA = new Float32Array(N);
  const bgB = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    const p = coarseProb[i];
    if (p >= 0.88) {
      fgW[i] = 1;
      fgL[i] = L[i];
      fgA[i] = A[i];
      fgB[i] = B[i];
    } else if (p <= 0.12) {
      bgW[i] = 1;
      bgL[i] = L[i];
      bgA[i] = A[i];
      bgB[i] = B[i];
    }
  }

  const r = bandRadius;
  const sFgW = boxSum(fgW, W, H, r);
  const sFgL = boxSum(fgL, W, H, r);
  const sFgA = boxSum(fgA, W, H, r);
  const sFgB = boxSum(fgB, W, H, r);
  const sBgW = boxSum(bgW, W, H, r);
  const sBgL = boxSum(bgL, W, H, r);
  const sBgA = boxSum(bgA, W, H, r);
  const sBgB = boxSum(bgB, W, H, r);

  const colorProb = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    const p = coarseProb[i];
    const fw = sFgW[i];
    const bw = sBgW[i];
    if (fw > 8 && bw > 8 && p > 0.02 && p < 0.98) {
      const fL = sFgL[i] / fw;
      const fA = sFgA[i] / fw;
      const fB = sFgB[i] / fw;
      const bL = sBgL[i] / bw;
      const bA = sBgA[i] / bw;
      const bB = sBgB[i] / bw;
      const dFg = Math.hypot((L[i] - fL) * 0.85, (A[i] - fA) * 2.6, (B[i] - fB) * 2.6);
      const dBg = Math.hypot((L[i] - bL) * 0.85, (A[i] - bA) * 2.6, (B[i] - bB) * 2.6);
      const sep = Math.hypot((fL - bL) * 0.85, (fA - bA) * 2.6, (fB - bB) * 2.6);
      if (sep > 10) {
        const affinity = dBg / (dFg + dBg + 1e-4);
        const colorTrust = Math.min(0.9, (sep - 10) / 24);
        const mixed = affinity * colorTrust + p * (1 - colorTrust);
        colorProb[i] = 1 / (1 + Math.exp(-(mixed - 0.5) * 14));
      } else {
        colorProb[i] = p;
      }
    } else {
      colorProb[i] = p >= 0.5 ? 1 : 0;
    }
  }
  return rgbGuidedFilter(rgba, colorProb, W, H, 4, 0.00025);
}

function keepPrimaryComponents(alpha, W, H) {
  const N = W * H;
  const bin = new Uint8Array(N);
  for (let i = 0; i < N; i++) bin[i] = alpha[i] >= 125 ? 1 : 0;
  const labels = new Int32Array(N);
  const sizes = [0];
  const queue = new Int32Array(N);
  let nextLabel = 1;
  for (let i = 0; i < N; i++) {
    if (!bin[i] || labels[i]) continue;
    const lbl = nextLabel++;
    let head = 0;
    let tail = 0;
    let count = 0;
    queue[tail++] = i;
    labels[i] = lbl;
    while (head < tail) {
      const cur = queue[head++];
      count++;
      const x = cur % W;
      const y = (cur - x) / W;
      if (x > 0 && bin[cur - 1] && !labels[cur - 1]) {
        labels[cur - 1] = lbl;
        queue[tail++] = cur - 1;
      }
      if (x + 1 < W && bin[cur + 1] && !labels[cur + 1]) {
        labels[cur + 1] = lbl;
        queue[tail++] = cur + 1;
      }
      if (y > 0 && bin[cur - W] && !labels[cur - W]) {
        labels[cur - W] = lbl;
        queue[tail++] = cur - W;
      }
      if (y + 1 < H && bin[cur + W] && !labels[cur + W]) {
        labels[cur + W] = lbl;
        queue[tail++] = cur + W;
      }
    }
    sizes.push(count);
  }
  let maxSize = 0;
  for (let l = 1; l < sizes.length; l++) {
    if (sizes[l] > maxSize) maxSize = sizes[l];
  }
  const keep = new Uint8Array(sizes.length);
  for (let l = 1; l < sizes.length; l++) {
    if (sizes[l] >= maxSize * 0.12) keep[l] = 1;
  }
  const keptCore = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    if (labels[i] && keep[labels[i]]) keptCore[i] = 1;
  }
  const coreSum = boxSum(keptCore, W, H, 3);
  const out = new Uint8Array(N);
  for (let i = 0; i < N; i++) out[i] = coreSum[i] > 0 ? alpha[i] : 0;
  return out;
}

function studioIronAndSoftbox(rgba, alpha, W, H) {
  const N = W * H;
  const L = new Float32Array(N);
  const A = new Float32Array(N);
  const B = new Float32Array(N);
  const mask = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    const al = alpha[i];
    if (al > 15) {
      const [l, a, b] = rgbToLab(rgba[i * 4], rgba[i * 4 + 1], rgba[i * 4 + 2]);
      L[i] = l / 100;
      A[i] = a;
      B[i] = b;
      mask[i] = al >= 220 ? 1.0 : al / 255;
    }
  }

  const minDim = Math.min(W, H);
  const rTex = Math.max(2, Math.round(minDim * 0.0028));
  const rWrink1 = Math.max(18, Math.round(minDim * 0.032));
  const rWrink2 = Math.max(32, Math.round(minDim * 0.056));
  const rDiff = Math.max(68, Math.round(minDim * 0.12));

  const L_tex = maskedGuidedFilter(L, L, mask, W, H, rTex, 0.00055);
  const L_iron1 = maskedGuidedFilter(L_tex, L_tex, mask, W, H, rWrink1, 0.015);
  const L_iron = maskedGuidedFilter(L_iron1, L_iron1, mask, W, H, rWrink2, 0.028);

  let L_env = new Float32Array(L_iron);
  for (let iter = 0; iter < 5; iter++) {
    const diffused = maskedGuidedFilter(L_iron1, L_env, mask, W, H, rDiff, 0.014);
    for (let i = 0; i < N; i++) {
      if (mask[i] > 0.2) L_env[i] = Math.max(L_env[i], diffused[i]);
    }
  }
  L_env = maskedGuidedFilter(L_iron1, L_env, mask, W, H, Math.round(rDiff * 0.55), 0.012);

  const structEdge = new Float32Array(N);
  for (let y = 2; y < H - 2; y++) {
    for (let x = 2; x < W - 2; x++) {
      const i = y * W + x;
      if (mask[i] < 0.3) continue;
      const dL1 = Math.hypot(L[i + 1] - L[i - 1], L[i + W] - L[i - W]);
      const dC =
        (Math.hypot(A[i + 2] - A[i - 2], A[i + 2 * W] - A[i - 2 * W]) +
          Math.hypot(B[i + 2] - B[i - 2], B[i + 2 * W] - B[i - 2 * W])) /
        100;
      const score = Math.max((dL1 - 0.095) / 0.11, (dC - 0.06) / 0.09);
      structEdge[i] = Math.max(0, Math.min(1, score));
    }
  }
  const structSmooth = boxSum(structEdge, W, H, 2);

  const out = new Uint8ClampedArray(rgba);
  for (let i = 0; i < N; i++) {
    if (alpha[i] <= 15) continue;
    const prot = Math.min(1, structSmooth[i] / 10);
    const micro = L[i] - L_tex[i];
    const crease = L_tex[i] - L_iron[i];
    const castShadow = Math.max(0, L_env[i] - L_iron[i]);

    const creaseKeep = prot * 0.95 + (1 - prot) * (crease < 0 ? 0.06 : 0.12);
    const darkGuard = Math.min(1, Math.max(0, (L_iron[i] - 0.16) / 0.16));
    const shadowLift = Math.min(0.22, castShadow) * (1 - prot) * 0.8 * darkGuard;

    let newL = L_iron[i] + crease * creaseKeep + shadowLift + micro * 1.1;
    newL = newL + 0.02 * newL * (1 - newL) * 4;
    let L100 = Math.max(0, Math.min(98.5, newL * 100));

    let aVal = A[i];
    let bVal = B[i];
    const chroma = Math.hypot(aVal, bVal);
    if (L100 > 73 && chroma < 11) {
      const wf = Math.min(1, (L100 - 73) / 14) * (1 - chroma / 11);
      aVal *= 1 - 0.65 * wf;
      bVal *= 1 - 0.72 * wf;
      L100 = Math.min(97.5, L100 + 2.5 * wf);
    }

    const [nr, ng, nb] = labToRgb(L100, aVal, bVal);
    out[i * 4] = nr;
    out[i * 4 + 1] = ng;
    out[i * 4 + 2] = nb;
  }
  return out;
}

function decontaminateEdges(rgba, alpha, W, H) {
  const N = W * H;
  const sR = new Float32Array(N);
  const sG = new Float32Array(N);
  const sB = new Float32Array(N);
  const sW = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    if (alpha[i] >= 245) {
      sR[i] = rgba[i * 4];
      sG[i] = rgba[i * 4 + 1];
      sB[i] = rgba[i * 4 + 2];
      sW[i] = 1;
    }
  }
  const wSum = boxSum(sW, W, H, 5);
  const rSum = boxSum(sR, W, H, 5);
  const gSum = boxSum(sG, W, H, 5);
  const bSum = boxSum(sB, W, H, 5);
  const out = new Uint8ClampedArray(rgba);
  for (let i = 0; i < N; i++) {
    const a = alpha[i];
    if (a > 0 && a < 245 && wSum[i] > 0.5) {
      const blend = 1 - a / 245;
      out[i * 4] = Math.round(rgba[i * 4] * (1 - blend) + (rSum[i] / wSum[i]) * blend);
      out[i * 4 + 1] = Math.round(rgba[i * 4 + 1] * (1 - blend) + (gSum[i] / wSum[i]) * blend);
      out[i * 4 + 2] = Math.round(rgba[i * 4 + 2] * (1 - blend) + (bSum[i] / wSum[i]) * blend);
    }
  }
  return out;
}

async function runSegformer(srcBuf) {
  const session = await getSegformerSession();
  const { data: rgb512 } = await sharp(srcBuf)
    .resize(512, 512, { fit: 'fill' })
    .removeAlpha()
    .raw()
    .toBuffer({ resolveWithObject: true });

  const mean = [0.485, 0.456, 0.406];
  const std = [0.229, 0.224, 0.225];
  const plane = 512 * 512;
  const inp = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    inp[i] = (rgb512[i * 3] / 255 - mean[0]) / std[0];
    inp[plane + i] = (rgb512[i * 3 + 1] / 255 - mean[1]) / std[1];
    inp[2 * plane + i] = (rgb512[i * 3 + 2] / 255 - mean[2]) / std[2];
  }

  const inputTensor = new ort.Tensor('float32', inp, [1, 3, 512, 512]);
  const res = await session.run({ [session.inputNames[0]]: inputTensor });
  inputTensor.dispose();

  const logits = res[segSession.outputNames[0]];
  const [, C, sh, sw] = logits.dims;
  const data = logits.data;
  const sp = sw * sh;
  const garmentProb = new Float32Array(sp);
  let garmentArea = 0;
  for (let p = 0; p < sp; p++) {
    let maxV = -Infinity;
    for (let c = 0; c < C; c++) {
      if (data[c * sp + p] > maxV) maxV = data[c * sp + p];
    }
    let sumExp = 0;
    let garmentExp = 0;
    for (let c = 0; c < C; c++) {
      const e = Math.exp(data[c * sp + p] - maxV);
      sumExp += e;
      if (GARMENT_CLASSES.has(c)) garmentExp += e;
    }
    const gp = garmentExp / sumExp;
    garmentProb[p] = gp;
    if (gp >= 0.5) garmentArea++;
  }
  logits.dispose();

  return { garmentProb, sw, sh, coverage: garmentArea / sp };
}

async function runRmbg(srcBuf) {
  const session = await getRmbgSession();
  const { data: rgb1024 } = await sharp(srcBuf)
    .resize(1024, 1024, { fit: 'fill' })
    .removeAlpha()
    .raw()
    .toBuffer({ resolveWithObject: true });

  const plane = 1024 * 1024;
  const inp = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    inp[i] = rgb1024[i * 3] / 255 - 0.5;
    inp[plane + i] = rgb1024[i * 3 + 1] / 255 - 0.5;
    inp[2 * plane + i] = rgb1024[i * 3 + 2] / 255 - 0.5;
  }

  const inputTensor = new ort.Tensor('float32', inp, [1, 3, 1024, 1024]);
  const res = await session.run({ [session.inputNames[0]]: inputTensor });
  inputTensor.dispose();

  const outputTensor = res[session.outputNames[0]];
  const raw = outputTensor.data;
  let mn = Infinity;
  let mx = -Infinity;
  for (let i = 0; i < raw.length; i++) {
    if (raw[i] < mn) mn = raw[i];
    if (raw[i] > mx) mx = raw[i];
  }
  const span = mx - mn > 1e-6 ? mx - mn : 1;
  const prob = new Float32Array(plane);
  for (let i = 0; i < plane; i++) prob[i] = (raw[i] - mn) / span;
  outputTensor.dispose();

  return prob;
}

/**
 * Enhances a garment/footwear photo onto a centered pure-white #FFFFFF studio background.
 */
export async function enhanceGarmentStudio(
  srcBuf,
  { dewrinkle = true, outputFormat = 'jpeg' } = {},
) {
  const startedAt = Date.now();
  const meta = await sharp(srcBuf).metadata();
  if (!meta.width || !meta.height || meta.width * meta.height > MAX_INPUT_PIXELS) {
    throw new Error('Invalid or oversized image dimensions');
  }

  const orientedBuf = await sharp(srcBuf)
    .rotate()
    .resize({
      width: MAX_PROCESS_DIM,
      height: MAX_PROCESS_DIM,
      fit: 'inside',
      withoutEnlargement: true,
    })
    .toBuffer();

  const { data: rgbaRaw, info } = await sharp(orientedBuf)
    .ensureAlpha()
    .raw()
    .toBuffer({ resolveWithObject: true });
  const W = info.width;
  const H = info.height;

  const rmbgProb1024 = await runRmbg(orientedBuf);
  const rmbgFull = bilinearResizeFloat(rmbgProb1024, 1024, 1024, W, H);

  let rmbgFg = 0;
  let borderTouch = 0;
  for (let i = 0; i < W * H; i++) {
    if (rmbgFull[i] >= 0.5) rmbgFg++;
  }
  for (let x = 0; x < W; x++) {
    if (rmbgFull[x] >= 0.5) borderTouch++;
    if (rmbgFull[(H - 1) * W + x] >= 0.5) borderTouch++;
  }
  for (let y = 0; y < H; y++) {
    if (rmbgFull[y * W] >= 0.5) borderTouch++;
    if (rmbgFull[y * W + W - 1] >= 0.5) borderTouch++;
  }
  const rmbgArea = rmbgFg / (W * H);
  const borderFrac = borderTouch / (2 * W + 2 * H);

  let finalProb = rmbgFull;
  let mode = 'rmbg_clean';

  // Lazy SegFormer loading: only load/run when RMBG likely grabbed surrounding furniture/props.
  if (rmbgArea > 0.42 || borderFrac > 0.05) {
    const seg = await runSegformer(orientedBuf);
    const segUp = bilinearResizeFloat(seg.garmentProb, seg.sw, seg.sh, W, H);
    let segInsideRmbg = 0;
    let segTotal = 0;
    for (let i = 0; i < W * H; i++) {
      if (segUp[i] >= 0.5) {
        segTotal++;
        if (rmbgFull[i] >= 0.5) segInsideRmbg++;
      }
    }
    const segInRmbg = segTotal > 0 ? segInsideRmbg / segTotal : 0;

    if (seg.coverage >= 0.15 && segInRmbg >= 0.85 && (rmbgArea > 0.56 || borderFrac > 0.16)) {
      const refinedSeg = refineMaskWithLocalColorAffinity(
        rgbaRaw,
        segUp,
        W,
        H,
        Math.max(16, Math.round(Math.min(W, H) * 0.028)),
      );
      finalProb = new Float32Array(W * H);
      for (let i = 0; i < W * H; i++) {
        finalProb[i] = Math.min(refinedSeg[i], rmbgFull[i] >= 0.15 ? 1.0 : rmbgFull[i] * 5);
      }
      mode = 'seg_affinity+rmbg';
    } else if (seg.coverage >= 0.25 && segInRmbg >= 0.85 && (rmbgArea > 0.42 || borderFrac > 0.05)) {
      const segSnapped = rgbGuidedFilter(rgbaRaw, segUp, W, H, 6, 0.0005);
      finalProb = new Float32Array(W * H);
      for (let i = 0; i < W * H; i++) {
        const s = segSnapped[i];
        const gate = s >= 0.22 ? 1.0 : s <= 0.06 ? 0.0 : (s - 0.06) / 0.16;
        finalProb[i] = rmbgFull[i] * gate;
      }
      mode = 'rmbg_seg_trimmed';
    }
  }

  const alpha = new Uint8Array(W * H);
  for (let i = 0; i < W * H; i++) {
    const p = finalProb[i];
    if (p <= 0.36) alpha[i] = 0;
    else if (p >= 0.76) alpha[i] = 255;
    else alpha[i] = Math.round(((p - 0.36) / (0.76 - 0.36)) * 255);
  }
  const cleanAlpha = keepPrimaryComponents(alpha, W, H);

  const baseRgb = dewrinkle !== false ? studioIronAndSoftbox(rgbaRaw, cleanAlpha, W, H) : rgbaRaw;
  const decontam = decontaminateEdges(baseRgb, cleanAlpha, W, H);

  let minX = W;
  let minY = H;
  let maxX = 0;
  let maxY = 0;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (cleanAlpha[y * W + x] > 10) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  if (maxX < minX || maxY < minY) {
    minX = 0;
    minY = 0;
    maxX = W - 1;
    maxY = H - 1;
  }

  const finalRgb = Buffer.alloc(W * H * 3);
  for (let i = 0; i < W * H; i++) {
    const a = cleanAlpha[i];
    if (a === 255) {
      finalRgb[i * 3] = decontam[i * 4];
      finalRgb[i * 3 + 1] = decontam[i * 4 + 1];
      finalRgb[i * 3 + 2] = decontam[i * 4 + 2];
    } else if (a === 0) {
      finalRgb[i * 3] = 255;
      finalRgb[i * 3 + 1] = 255;
      finalRgb[i * 3 + 2] = 255;
    } else {
      const af = a / 255;
      const inv = 1 - af;
      finalRgb[i * 3] = Math.round(decontam[i * 4] * af + 255 * inv);
      finalRgb[i * 3 + 1] = Math.round(decontam[i * 4 + 1] * af + 255 * inv);
      finalRgb[i * 3 + 2] = Math.round(decontam[i * 4 + 2] * af + 255 * inv);
    }
  }

  const bw = Math.max(1, maxX - minX + 1);
  const bh = Math.max(1, maxY - minY + 1);
  const pad = Math.round(Math.max(bw, bh) * 0.07);
  const outWidth = bw + pad * 2;
  const outHeight = bh + pad * 2;

  const cropBuf = await sharp(finalRgb, { raw: { width: W, height: H, channels: 3 } })
    .extract({ left: minX, top: minY, width: bw, height: bh })
    .png()
    .toBuffer();

  const canvas = sharp({
    create: {
      width: outWidth,
      height: outHeight,
      channels: 3,
      background: { r: 255, g: 255, b: 255 },
    },
  }).composite([{ input: cropBuf, left: pad, top: pad }]);

  let buffer;
  let mimeType = 'image/jpeg';
  if (outputFormat === 'png') {
    const pngBuf = await canvas.clone().png({ compressionLevel: 6 }).toBuffer();
    if (pngBuf.length <= MAX_OUTPUT_BYTES) {
      buffer = pngBuf;
      mimeType = 'image/png';
    }
  }

  if (!buffer) {
    let jpegBuf = await canvas.clone().jpeg({ quality: 95, chromaSubsampling: '4:4:4' }).toBuffer();
    if (jpegBuf.length > MAX_OUTPUT_BYTES) {
      jpegBuf = await canvas.jpeg({ quality: 90, chromaSubsampling: '4:4:4' }).toBuffer();
    }
    buffer = jpegBuf;
    mimeType = 'image/jpeg';
  }

  return {
    buffer,
    mimeType,
    width: outWidth,
    height: outHeight,
    mode,
    dewrinkled: dewrinkle !== false,
    latencyMs: Date.now() - startedAt,
  };
}
