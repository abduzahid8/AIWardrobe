import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFileSync, spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import sharp from 'sharp';
import {
  BOT_USER_AGENT,
  isBlockedHttpStatus,
  politeFetch,
  sleep,
} from './normalizer.mjs';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const SWIFT_SOURCE_PATH = path.join(__dirname, 'apple-vision-filter.swift');
const COMPILED_BINARY_PATH = path.join(os.tmpdir(), 'aiwardrobe-apple-vision-filter-v1');

export const DEFAULT_BG_THRESHOLDS = {
  minBorderLuma: 175,
  maxBorderStdDev: 32,
  maxBorderEdgeRatio: 0.14,
  maxCornerDelta: 55,
  maxSkinToneRatioUpper: 0.12,
};

let cachedCompileResult = null;

/**
 * Compiles `apple-vision-filter.swift` into `os.tmpdir()/aiwardrobe-apple-vision-filter-v1`
 * on macOS (never writing compiled binaries into the repo).
 */
export function compileAppleVisionHelper({ force = false } = {}) {
  if (process.platform !== 'darwin') {
    return { available: false, binaryPath: null, compiled: false, reason: 'non_macos' };
  }
  if (!force && cachedCompileResult?.available && fs.existsSync(cachedCompileResult.binaryPath)) {
    return cachedCompileResult;
  }
  if (!fs.existsSync(SWIFT_SOURCE_PATH)) {
    return { available: false, binaryPath: null, compiled: false, reason: 'swift_source_missing' };
  }

  const srcStat = fs.statSync(SWIFT_SOURCE_PATH);
  if (!force && fs.existsSync(COMPILED_BINARY_PATH)) {
    const binStat = fs.statSync(COMPILED_BINARY_PATH);
    if (binStat.mtimeMs >= srcStat.mtimeMs && binStat.size > 0) {
      cachedCompileResult = { available: true, binaryPath: COMPILED_BINARY_PATH, compiled: false };
      return cachedCompileResult;
    }
  }

  const tmpOut = `${COMPILED_BINARY_PATH}.${process.pid}.${Date.now()}`;
  try {
    execFileSync('swiftc', ['-O', SWIFT_SOURCE_PATH, '-o', tmpOut], {
      stdio: ['ignore', 'pipe', 'pipe'],
      timeout: 120000,
    });
    fs.renameSync(tmpOut, COMPILED_BINARY_PATH);
    cachedCompileResult = { available: true, binaryPath: COMPILED_BINARY_PATH, compiled: true };
    return cachedCompileResult;
  } catch (err) {
    try {
      if (fs.existsSync(tmpOut)) fs.unlinkSync(tmpOut);
    } catch {
      // ignore cleanup error
    }
    return {
      available: false,
      binaryPath: null,
      compiled: false,
      reason: `swiftc_failed: ${err?.message || String(err)}`,
    };
  }
}

function rgbToLuma(r, g, b) {
  return 0.299 * r + 0.587 * g + 0.114 * b;
}

function isSkinTonePixel(r, g, b) {
  if (!(r > 95 && g > 40 && b > 20)) return false;
  const maxC = Math.max(r, g, b);
  const minC = Math.min(r, g, b);
  if (maxC - minC <= 15) return false;
  if (Math.abs(r - g) <= 15) return false;
  if (!(r > g && r > b)) return false;
  const cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
  const cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;
  return cb >= 77 && cb <= 127 && cr >= 133 && cr <= 173;
}

/**
 * Analyzes outer 8% perimeter frame + 4 corners via `sharp` raw RGB pixels to gate
 * clean white/off-white/light-neutral studio product backgrounds.
 */
export async function analyzeBackgroundCleanliness(imageBuffer, options = {}) {
  const minBorderLuma = options.minBorderLuma ?? DEFAULT_BG_THRESHOLDS.minBorderLuma;
  const maxBorderStdDev = options.maxBorderStdDev ?? DEFAULT_BG_THRESHOLDS.maxBorderStdDev;
  const maxBorderEdgeRatio = options.maxBorderEdgeRatio ?? DEFAULT_BG_THRESHOLDS.maxBorderEdgeRatio;
  const maxCornerDelta = options.maxCornerDelta ?? DEFAULT_BG_THRESHOLDS.maxCornerDelta;

  const { data, info } = await sharp(imageBuffer, { limitInputPixels: 50_000_000 })
    .rotate()
    .resize(256, 256, { fit: 'inside', withoutEnlargement: true })
    .flatten({ background: { r: 255, g: 255, b: 255 } })
    .toColourspace('srgb')
    .raw()
    .toBuffer({ resolveWithObject: true });

  const { width, height, channels } = info;
  const lumaAt = (x, y) => {
    const idx = (y * width + x) * channels;
    return rgbToLuma(data[idx], data[idx + 1], data[idx + 2]);
  };

  const stripH = Math.max(2, Math.round(height * 0.08));
  const stripW = Math.max(2, Math.round(width * 0.08));
  const bottomExcludeStart = Math.floor(width * 0.3);
  const bottomExcludeEnd = Math.ceil(width * 0.7);

  const borderLumas = [];
  let edgePairs = 0;
  let edgeJumps = 0;

  // Top strip
  for (let y = 0; y < stripH; y++) {
    let prev = null;
    for (let x = 0; x < width; x++) {
      const l = lumaAt(x, y);
      borderLumas.push(l);
      if (prev !== null) {
        edgePairs += 1;
        if (Math.abs(l - prev) > 22) edgeJumps += 1;
      }
      prev = l;
    }
  }

  // Bottom strip (excluding middle 40% slightly for shoes/trousers standing on studio floor)
  for (let y = Math.max(stripH, height - stripH); y < height; y++) {
    for (const [segStart, segEnd] of [
      [0, bottomExcludeStart],
      [bottomExcludeEnd, width],
    ]) {
      let prev = null;
      for (let x = segStart; x < segEnd; x++) {
        const l = lumaAt(x, y);
        borderLumas.push(l);
        if (prev !== null) {
          edgePairs += 1;
          if (Math.abs(l - prev) > 22) edgeJumps += 1;
        }
        prev = l;
      }
    }
  }

  // Left & right strips (between top and bottom strips)
  const midYEnd = Math.max(stripH, height - stripH);
  for (const [xStart, xEnd] of [
    [0, stripW],
    [Math.max(stripW, width - stripW), width],
  ]) {
    for (let x = xStart; x < xEnd; x++) {
      let prev = null;
      for (let y = stripH; y < midYEnd; y++) {
        const l = lumaAt(x, y);
        borderLumas.push(l);
        if (prev !== null) {
          edgePairs += 1;
          if (Math.abs(l - prev) > 22) edgeJumps += 1;
        }
        prev = l;
      }
    }
  }

  const count = borderLumas.length || 1;
  let sum = 0;
  for (const l of borderLumas) sum += l;
  const borderMeanLuma = sum / count;

  let sqDiffSum = 0;
  for (const l of borderLumas) {
    const d = l - borderMeanLuma;
    sqDiffSum += d * d;
  }
  const borderStdDev = Math.sqrt(sqDiffSum / count);
  const borderEdgeRatio = edgePairs > 0 ? edgeJumps / edgePairs : 0;

  // 4 corners mean luma
  const cornerPatches = [
    [0, stripW, 0, stripH],
    [Math.max(0, width - stripW), width, 0, stripH],
    [0, stripW, Math.max(0, height - stripH), height],
    [Math.max(0, width - stripW), width, Math.max(0, height - stripH), height],
  ];
  const cornerMeans = cornerPatches.map(([x0, x1, y0, y1]) => {
    let cSum = 0;
    let cCount = 0;
    for (let y = y0; y < y1; y++) {
      for (let x = x0; x < x1; x++) {
        cSum += lumaAt(x, y);
        cCount += 1;
      }
    }
    return cCount > 0 ? cSum / cCount : borderMeanLuma;
  });
  const cornerDelta = Math.max(...cornerMeans) - Math.min(...cornerMeans);

  // Upper 55% skin-tone pixel ratio (extra Linux/non-macOS guard)
  const upperHeight = Math.max(1, Math.ceil(height * 0.55));
  let skinPixels = 0;
  let upperPixels = 0;
  for (let y = 0; y < upperHeight; y++) {
    for (let x = 0; x < width; x++) {
      const idx = (y * width + x) * channels;
      upperPixels += 1;
      if (isSkinTonePixel(data[idx], data[idx + 1], data[idx + 2])) {
        skinPixels += 1;
      }
    }
  }
  const skinToneRatioUpper = upperPixels > 0 ? skinPixels / upperPixels : 0;

  const bgClean =
    borderMeanLuma >= minBorderLuma &&
    borderStdDev <= maxBorderStdDev &&
    borderEdgeRatio <= maxBorderEdgeRatio &&
    cornerDelta <= maxCornerDelta;

  return {
    bgClean,
    width,
    height,
    borderMeanLuma: Math.round(borderMeanLuma * 100) / 100,
    borderStdDev: Math.round(borderStdDev * 100) / 100,
    borderEdgeRatio: Math.round(borderEdgeRatio * 10000) / 10000,
    cornerDelta: Math.round(cornerDelta * 100) / 100,
    skinToneRatioUpper: Math.round(skinToneRatioUpper * 10000) / 10000,
  };
}

function runAppleVisionOnPaths(binaryPath, filePaths) {
  return new Promise((resolve, reject) => {
    const child = spawn(binaryPath, ['--jsonl-stdin'], {
      stdio: ['pipe', 'pipe', 'pipe'],
    });
    let stdout = '';
    let stderr = '';
    child.stdout.on('data', (chunk) => {
      stdout += chunk.toString('utf8');
    });
    child.stderr.on('data', (chunk) => {
      stderr += chunk.toString('utf8');
    });
    child.on('error', reject);
    child.on('close', (code) => {
      if (code !== 0 && !stdout.trim()) {
        reject(new Error(`apple-vision-filter exited ${code}: ${stderr.trim()}`));
        return;
      }
      const byPath = new Map();
      for (const line of stdout.split(/\r?\n/)) {
        const trimmed = line.trim();
        if (!trimmed) continue;
        try {
          const obj = JSON.parse(trimmed);
          if (obj?.path) byPath.set(obj.path, obj);
        } catch {
          // ignore unparseable line
        }
      }
      resolve(byPath);
    });

    const payload = filePaths.map((p) => JSON.stringify({ path: p })).join('\n') + '\n';
    child.stdin.write(payload);
    child.stdin.end();
  });
}

function evaluateDecision(bg, vision, options = {}) {
  const minBorderLuma = options.minBorderLuma ?? DEFAULT_BG_THRESHOLDS.minBorderLuma;
  const maxBorderStdDev = options.maxBorderStdDev ?? DEFAULT_BG_THRESHOLDS.maxBorderStdDev;
  const maxBorderEdgeRatio = options.maxBorderEdgeRatio ?? DEFAULT_BG_THRESHOLDS.maxBorderEdgeRatio;
  const maxCornerDelta = options.maxCornerDelta ?? DEFAULT_BG_THRESHOLDS.maxCornerDelta;
  const maxSkinToneRatioUpper =
    options.maxSkinToneRatioUpper ?? DEFAULT_BG_THRESHOLDS.maxSkinToneRatioUpper;

  const reasons = [];
  let personDetected = false;

  if (vision && !vision.error) {
    if ((vision.faceCount || 0) > 0) {
      personDetected = true;
      reasons.push(`face_detected(count=${vision.faceCount},conf=${vision.maxFaceConfidence})`);
    }
    if ((vision.humanCount || 0) > 0 && (vision.maxHumanConfidence || 0) >= 0.35) {
      personDetected = true;
      reasons.push(`human_detected(count=${vision.humanCount},conf=${vision.maxHumanConfidence})`);
    }
    if ((vision.poseKeypointsCount || 0) >= 3) {
      personDetected = true;
      reasons.push(`pose_detected(poses=${vision.poseCount},keypoints=${vision.poseKeypointsCount})`);
    }
  } else if (bg.skinToneRatioUpper >= maxSkinToneRatioUpper) {
    personDetected = true;
    reasons.push(`skin_tone_upper(${bg.skinToneRatioUpper}>=${maxSkinToneRatioUpper})`);
  }

  const metrics = {
    ...bg,
    appleVisionUsed: Boolean(vision && !vision.error),
    faceCount: vision?.faceCount ?? 0,
    maxFaceConfidence: vision?.maxFaceConfidence ?? 0,
    humanCount: vision?.humanCount ?? 0,
    maxHumanConfidence: vision?.maxHumanConfidence ?? 0,
    poseCount: vision?.poseCount ?? 0,
    poseKeypointsCount: vision?.poseKeypointsCount ?? 0,
    visionError: vision?.error ?? null,
  };

  if (personDetected) {
    return {
      pass: false,
      verdict: 'reject_person_or_model',
      reasons,
      metrics,
    };
  }

  if (!bg.bgClean) {
    if (bg.borderMeanLuma < minBorderLuma) reasons.push(`dark_border(luma=${bg.borderMeanLuma}<${minBorderLuma})`);
    if (bg.borderStdDev > maxBorderStdDev) reasons.push(`noisy_border(std=${bg.borderStdDev}>${maxBorderStdDev})`);
    if (bg.borderEdgeRatio > maxBorderEdgeRatio) reasons.push(`busy_border(edge=${bg.borderEdgeRatio}>${maxBorderEdgeRatio})`);
    if (bg.cornerDelta > maxCornerDelta) reasons.push(`uneven_corners(delta=${bg.cornerDelta}>${maxCornerDelta})`);
    return {
      pass: false,
      verdict: 'reject_busy_background',
      reasons,
      metrics,
    };
  }

  return {
    pass: true,
    verdict: 'pass_product_only',
    reasons: [],
    metrics,
  };
}

/**
 * Classifies a single product image (file path or Buffer) using Apple Vision
 * (face, human full/upper, body pose) + `sharp` clean studio background metrics.
 */
export async function classifyProductImage(imagePathOrBuffer, options = {}) {
  let buffer;
  let filePath = null;
  let tmpFile = null;

  try {
    if (typeof imagePathOrBuffer === 'string') {
      filePath = path.resolve(imagePathOrBuffer);
      buffer = fs.readFileSync(filePath);
    } else if (Buffer.isBuffer(imagePathOrBuffer) || imagePathOrBuffer instanceof Uint8Array) {
      buffer = Buffer.isBuffer(imagePathOrBuffer)
        ? imagePathOrBuffer
        : Buffer.from(imagePathOrBuffer);
    } else {
      throw new Error('classifyProductImage expects a file path string or Buffer.');
    }

    const bg = await analyzeBackgroundCleanliness(buffer, options);

    let vision = options.visionResult ?? null;
    if (!vision && typeof options.runVision === 'function') {
      vision = await options.runVision(filePath || buffer);
    } else if (!vision && !options.skipAppleVision) {
      const helper = compileAppleVisionHelper();
      if (helper.available && helper.binaryPath) {
        let targetPath = filePath;
        if (!targetPath) {
          tmpFile = path.join(
            os.tmpdir(),
            `aiw-vision-${process.pid}-${crypto.randomBytes(6).toString('hex')}.img`
          );
          fs.writeFileSync(tmpFile, buffer);
          targetPath = tmpFile;
        }
        const resultsMap = await runAppleVisionOnPaths(helper.binaryPath, [targetPath]);
        vision = resultsMap.get(targetPath) || null;
      }
    }

    return evaluateDecision(bg, vision, options);
  } finally {
    if (tmpFile) {
      try {
        fs.unlinkSync(tmpFile);
      } catch {
        // ignore cleanup failure
      }
    }
  }
}

/**
 * Efficiently classifies a batch of images using a single `--jsonl-stdin` Apple Vision
 * process plus bounded-concurrency `sharp` background analysis.
 */
export async function classifyProductImageBatch(items, options = {}) {
  if (!Array.isArray(items) || items.length === 0) return [];

  const concurrency = Math.max(1, Number(options.concurrency ?? 4));
  const prepared = [];
  const tempFiles = [];

  try {
    for (let i = 0; i < items.length; i++) {
      const entry = items[i];
      let filePath = null;
      let buffer = null;
      let id = String(i);

      if (typeof entry === 'string') {
        filePath = path.resolve(entry);
        id = entry;
      } else if (Buffer.isBuffer(entry) || entry instanceof Uint8Array) {
        buffer = Buffer.isBuffer(entry) ? entry : Buffer.from(entry);
      } else if (entry && typeof entry === 'object') {
        id = entry.id !== undefined ? String(entry.id) : entry.path || String(i);
        if (entry.path) filePath = path.resolve(entry.path);
        if (entry.buffer) {
          buffer = Buffer.isBuffer(entry.buffer) ? entry.buffer : Buffer.from(entry.buffer);
        }
      }

      if (!buffer && filePath && fs.existsSync(filePath)) {
        buffer = fs.readFileSync(filePath);
      }

      let visionPath = filePath;
      if (!visionPath && buffer && !options.skipAppleVision) {
        const tmp = path.join(
          os.tmpdir(),
          `aiw-vbatch-${process.pid}-${i}-${crypto.randomBytes(4).toString('hex')}.img`
        );
        fs.writeFileSync(tmp, buffer);
        tempFiles.push(tmp);
        visionPath = tmp;
      }

      prepared.push({ index: i, id, filePath, visionPath, buffer });
    }

    let visionMap = new Map();
    if (!options.skipAppleVision && typeof options.runVision !== 'function') {
      const helper = compileAppleVisionHelper();
      const pathsToInspect = prepared.map((p) => p.visionPath).filter(Boolean);
      if (helper.available && helper.binaryPath && pathsToInspect.length > 0) {
        visionMap = await runAppleVisionOnPaths(helper.binaryPath, pathsToInspect);
      }
    }

    const results = new Array(prepared.length);
    let cursor = 0;

    const worker = async () => {
      while (cursor < prepared.length) {
        const idx = cursor++;
        const item = prepared[idx];
        if (!item.buffer) {
          results[idx] = {
            id: item.id,
            path: item.filePath,
            pass: false,
            verdict: 'reject_decode_error',
            reasons: ['missing_or_unreadable_image'],
            metrics: null,
          };
          continue;
        }
        try {
          const bg = await analyzeBackgroundCleanliness(item.buffer, options);
          const vision =
            typeof options.runVision === 'function'
              ? await options.runVision(item.filePath || item.buffer)
              : item.visionPath
                ? visionMap.get(item.visionPath) || null
                : null;
          const decision = evaluateDecision(bg, vision, options);
          results[idx] = {
            id: item.id,
            path: item.filePath,
            ...decision,
          };
        } catch (err) {
          results[idx] = {
            id: item.id,
            path: item.filePath,
            pass: false,
            verdict: 'reject_decode_error',
            reasons: [err?.message || String(err)],
            metrics: null,
          };
        }
      }
    };

    const workers = Array.from({ length: Math.min(concurrency, prepared.length) }, () => worker());
    await Promise.all(workers);
    return results;
  } finally {
    for (const f of tempFiles) {
      try {
        fs.unlinkSync(f);
      } catch {
        // ignore cleanup error
      }
    }
  }
}

/**
 * Politely fetches up to `maxCandidates` (default 5) candidate HTTPS image URLs,
 * classifies each with `classifyProductImage`, and returns the first clean product-only image.
 */
export async function pickBestProductOnlyImage(candidateUrls, options = {}) {
  const maxCandidates = Math.max(1, Number(options.maxCandidates ?? 5));
  const delayMs = options.delayMs ?? 200;
  const timeoutMs = options.timeoutMs ?? 15000;

  const cleanUrls = [];
  const seen = new Set();
  for (const raw of Array.isArray(candidateUrls) ? candidateUrls : []) {
    if (cleanUrls.length >= maxCandidates) break;
    if (typeof raw !== 'string') continue;
    let val = raw.trim();
    if (!val) continue;
    if (val.startsWith('//')) val = `https:${val}`;
    try {
      const u = new URL(val);
      if (u.protocol !== 'https:') continue;
      const str = u.toString();
      if (seen.has(str)) continue;
      seen.add(str);
      cleanUrls.push(str);
    } catch {
      // ignore invalid URL
    }
  }

  const attempts = [];
  let lastClassification = null;
  let lastBuffer = null;

  for (let i = 0; i < cleanUrls.length; i++) {
    const url = cleanUrls[i];
    if (i > 0 && delayMs > 0) await sleep(delayMs);

    let res;
    try {
      res = await politeFetch(url, {
        fetch: options.fetch,
        timeoutMs,
        userAgent: options.userAgent || BOT_USER_AGENT,
        accept: 'image/jpeg,image/png,image/webp,image/*;q=0.8,*/*;q=0.5',
      });
    } catch (err) {
      attempts.push({ url, status: 'fetch_error', error: err?.message || String(err) });
      continue;
    }

    if (isBlockedHttpStatus(res.status)) {
      attempts.push({ url, status: 'blocked', httpStatus: res.status });
      break;
    }
    if (!res.ok) {
      attempts.push({ url, status: 'http_error', httpStatus: res.status });
      continue;
    }

    let buffer;
    try {
      buffer = Buffer.from(await res.arrayBuffer());
    } catch (err) {
      attempts.push({ url, status: 'read_error', error: err?.message || String(err) });
      continue;
    }

    let classification;
    try {
      classification = await classifyProductImage(buffer, options);
    } catch (err) {
      attempts.push({ url, status: 'decode_error', error: err?.message || String(err) });
      continue;
    }

    lastClassification = classification;
    lastBuffer = buffer;
    attempts.push({
      url,
      status: classification.verdict,
      pass: classification.pass,
      reasons: classification.reasons,
    });

    if (classification.pass) {
      return {
        pass: true,
        url,
        buffer,
        classification,
        attemptedCount: attempts.length,
        attempts,
      };
    }
  }

  return {
    pass: false,
    url: null,
    buffer: null,
    lastBuffer,
    classification: lastClassification,
    attemptedCount: attempts.length,
    attempts,
  };
}
