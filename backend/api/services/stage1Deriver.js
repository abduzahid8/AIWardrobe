import { spawn } from 'node:child_process';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import sharp from 'sharp';
import {
  BODY_SPEC_VERSION,
  VALID_GENDER_MODELS,
} from '../../mannequin-stage1/bodySpec3d.js';
import { mapToMannequinBucket, loadBucketParameters } from '../../mannequin-stage1/bucketMapper.js';
import { loadSafeImageBuffer } from './imageSecurity.js';

const API_DIR = path.dirname(fileURLToPath(import.meta.url));
const STAGE1_DIR = path.resolve(API_DIR, '../../mannequin-stage1');
const PYTHON_SCRIPT = path.join(STAGE1_DIR, 'pose_analysis.py');
const MODEL_PATH = process.env.STAGE1_POSE_MODEL ||
  path.join(STAGE1_DIR, 'models/pose_landmarker_heavy.task');
const MAX_WORKER_OUTPUT = 1024 * 1024;
const WORKER_TIMEOUT_MS = 90_000;

function codedError(message, statusCode, code) {
  const error = new Error(message);
  error.statusCode = statusCode;
  error.code = code;
  return error;
}

function round(value, places = 1) {
  if (!Number.isFinite(value)) return null;
  const multiplier = 10 ** places;
  return Math.round(value * multiplier) / multiplier;
}

function percentileConfidence(value) {
  return Math.max(0, Math.min(1, Number(value) || 0));
}

function getMannequinViews(bucketId) {
  const base = process.env.STAGE1_MANNEQUIN_ASSET_BASE_URL;
  if (!base) return { frontUrl: null, left34Url: null, right34Url: null };
  const root = new URL(base.endsWith('/') ? base : `${base}/`);
  if (root.protocol !== 'https:' || root.username || root.password) {
    throw codedError('Mannequin asset base URL must be a credential-free HTTPS URL', 500, 'STAGE1_ASSET_URL_INVALID');
  }
  const prefix = `mannequins/v1/${encodeURIComponent(bucketId)}/`;
  return {
    frontUrl: new URL(`${prefix}front_rgb.png`, root).toString(),
    left34Url: new URL(`${prefix}left34_rgb.png`, root).toString(),
    right34Url: new URL(`${prefix}right34_rgb.png`, root).toString(),
  };
}

async function runMediaPipe(imageBuffer, { pythonPath, modelPath, spawnImpl = spawn } = {}) {
  const python = pythonPath || process.env.STAGE1_PYTHON ||
    path.join(STAGE1_DIR, '.venv', 'bin', 'python');
  await Promise.all([fs.access(python), fs.access(PYTHON_SCRIPT), fs.access(modelPath || MODEL_PATH)])
    .catch(() => {
      throw codedError(
        'Stage 1 MediaPipe runtime is not installed; run scripts/mannequin-3d/setup_stage1_runtime.mjs',
        503,
        'STAGE1_RUNTIME_UNAVAILABLE'
      );
    });

  return new Promise((resolve, reject) => {
    const child = spawnImpl(python, [PYTHON_SCRIPT, '--model', modelPath || MODEL_PATH], {
      stdio: ['pipe', 'pipe', 'pipe'],
      windowsHide: true,
    });
    const stdout = [];
    const stderr = [];
    let outputLength = 0;
    let errorLength = 0;
    let settled = false;
    const timeout = setTimeout(() => {
      child.kill('SIGKILL');
      finish(codedError('Stage 1 pose analysis timed out', 503, 'STAGE1_TIMEOUT'));
    }, WORKER_TIMEOUT_MS);

    function finish(error, result) {
      if (settled) return;
      settled = true;
      clearTimeout(timeout);
      if (error) reject(error);
      else resolve(result);
    }

    child.on('error', () => finish(codedError('Stage 1 Python worker could not start', 503, 'STAGE1_RUNTIME_UNAVAILABLE')));
    child.stdout.on('data', (chunk) => {
      outputLength += chunk.length;
      if (outputLength > MAX_WORKER_OUTPUT) {
        child.kill('SIGKILL');
        finish(codedError('Stage 1 worker returned oversized output', 503, 'STAGE1_INVALID_OUTPUT'));
      } else {
        stdout.push(chunk);
      }
    });
    child.stderr.on('data', (chunk) => {
      if (errorLength < 8192) {
        const remaining = 8192 - errorLength;
        const bounded = chunk.subarray(0, remaining);
        stderr.push(bounded);
        errorLength += bounded.length;
      }
    });
    child.on('close', (code) => {
      if (settled) return;
      if (code !== 0) {
        const isInputFailure = Buffer.concat(stderr).toString('utf8').includes('ValueError:');
        finish(isInputFailure
          ? codedError('No usable person pose and segmentation were detected', 422, 'POSE_NOT_DETECTED')
          : codedError('Stage 1 MediaPipe analysis failed', 503, 'STAGE1_INFERENCE_FAILED'));
        return;
      }
      try {
        const result = JSON.parse(Buffer.concat(stdout).toString('utf8'));
        if (!result?.ratios || !result?.confidence || !Array.isArray(result.unknowns)) {
          throw new Error('incomplete worker result');
        }
        finish(null, result);
      } catch {
        finish(codedError('Stage 1 worker returned invalid analysis data', 503, 'STAGE1_INVALID_OUTPUT'));
      }
    });
    child.stdin.on('error', () => {});
    child.stdin.end(imageBuffer);
  });
}

function validateVlmResult(result) {
  const ratios = result?.ratios;
  if (!ratios || typeof ratios !== 'object') {
    throw codedError('OpenRouter refinement returned invalid ratios', 502, 'STAGE1_VLM_INVALID_RESPONSE');
  }
  const limits = {
    shoulderToHip: [0.35, 2.5],
    waistToHip: [0.3, 2.5],
    torsoToLeg: [0.1, 4],
    relativeMassIndex: [0, 1],
  };
  const refined = {};
  for (const [key, [min, max]] of Object.entries(limits)) {
    const value = ratios[key];
    if (value !== null && value !== undefined) {
      if (!Number.isFinite(value) || value < min || value > max) {
        throw codedError('OpenRouter refinement returned out-of-range ratios', 502, 'STAGE1_VLM_INVALID_RESPONSE');
      }
      refined[key] = value;
    }
  }
  return refined;
}

async function refineWithOpenRouter(imageBuffer) {
  const endpoint = new URL(process.env.OPENROUTER_BASE_URL || 'https://openrouter.ai/api/v1');
  if (endpoint.origin !== 'https://openrouter.ai') {
    throw codedError('Stage 1 photo refinement only permits the OpenRouter endpoint', 403, 'STAGE1_VLM_ENDPOINT_UNTRUSTED');
  }
  const [providerModule, jsonUtils] = await Promise.all([
    import('./ai/providers/openrouter.js'),
    import('./ai/jsonUtils.js'),
  ]);
  const provider = providerModule.default;
  if (!provider.isConfigured()) {
    throw codedError('OpenRouter refinement is enabled but no OpenRouter key is configured', 503, 'STAGE1_VLM_NOT_CONFIGURED');
  }
  const jpeg = await sharp(imageBuffer)
    .rotate()
    .resize({ width: 768, height: 768, fit: 'inside', withoutEnlargement: true })
    .jpeg({ quality: 72 })
    .toBuffer();
  const response = await provider.run('vision', {
    imageBase64: `data:image/jpeg;base64,${jpeg.toString('base64')}`,
    maxTokens: 300,
    temperature: 0,
    prompt: 'Estimate only visible body proportions from this photo. Do not identify the person, infer gender, age, health, or identity. Return only JSON: {"ratios":{"shoulderToHip":number|null,"waistToHip":number|null,"torsoToLeg":number|null,"relativeMassIndex":number|null}}. Use null for obscured or cropped measurements. relativeMassIndex is a visual silhouette fit signal from 0 to 1, not BMI.',
  }, 30_000);
  return validateVlmResult(jsonUtils.extractJSON(response.text));
}

function measurementsFromAnalysis(analysis, heightCm) {
  return {
    heightCm: round(heightCm),
    shoulderWidthCm: null,
    chestCm: null,
    waistCm: null,
    hipsCm: null,
    inseamCm: null,
  };
}

export async function deriveBodySpec3D(input, options = {}) {
  const genderModel = input?.genderModel;
  if (!VALID_GENDER_MODELS.includes(genderModel)) {
    throw codedError('genderModel must be explicitly selected as male or female', 400, 'INVALID_GENDER_MODEL');
  }
  if (input?.useVlmRefinement === true && process.env.STAGE1_ENABLE_OPENROUTER_VLM !== 'true') {
    throw codedError('OpenRouter refinement is disabled by server configuration', 409, 'STAGE1_VLM_DISABLED');
  }

  const started = Date.now();
  const imageInput = input.photoBase64 || input.photoUrl;
  const loadedImageBuffer = await loadSafeImageBuffer(imageInput, {
    allowLocalFiles: options.allowLocalFiles === true,
    allowRawBase64: true,
    fetchImpl: options.fetchImpl,
    dnsLookup: options.dnsLookup,
  });
  const imageBuffer = Buffer.from(loadedImageBuffer);
  try {
    let analysis = await (options.analyzeImage || runMediaPipe)(imageBuffer, options.workerOptions);

    let source = 'mediapipe_cpu';
    if (input.useVlmRefinement === true) {
      const refine = options.refineWithOpenRouter || refineWithOpenRouter;
      const refinedRatios = await refine(imageBuffer);
      analysis = { ...analysis, ratios: { ...analysis.ratios, ...refinedRatios } };
      source = 'mediapipe_openrouter_vlm';
    }

    const heightCm = input.heightCm === undefined || input.heightCm === null
      ? null
      : Number(input.heightCm);
    const mapping = mapToMannequinBucket({
      ...analysis,
      genderModel,
      estimatedMeasurementsCm: { heightCm },
    }, options.bucketParameters || loadBucketParameters(options.bucketParametersPath));
    const ratios = analysis.ratios;
    const overall = Math.min(
      percentileConfidence(analysis.confidence?.overall),
      Math.max(0.1, mapping.confidence)
    );
    const unknowns = [...analysis.unknowns, ...mapping.unknowns];
    if (heightCm === null) {
      unknowns.push('Absolute height and centimeter measurements are unknown because no height was provided.');
    } else {
      unknowns.push('Only user-provided height is known; uncalibrated single-photo widths and circumferences are not reported as measurements.');
    }
    if (analysis.framing !== 'full_body' && !unknowns.some((note) => note.startsWith('Lower-body'))) {
      unknowns.push('Lower-body proportions may be cropped or occluded.');
    }

    const bodySpec = {
      version: BODY_SPEC_VERSION,
      source,
      genderModel,
      mannequinBucketId: mapping.mannequinBucketId,
      bodyType: mapping.bodyType,
      ratios: {
        shoulderToHip: round(ratios.shoulderToHip, 4),
        waistToHip: round(ratios.waistToHip, 4),
        torsoToLeg: round(ratios.torsoToLeg, 4),
        relativeMassIndex: mapping.relativeMassIndex,
      },
      estimatedMeasurementsCm: measurementsFromAnalysis(analysis, heightCm),
      framing: analysis.framing,
      confidence: {
        overall: round(overall, 3),
        lowerBody: analysis.confidence?.lowerBody || 'low',
      },
      unknowns: [...new Set(unknowns)],
      mannequinViews: getMannequinViews(mapping.mannequinBucketId),
      retainSourcePhoto: false,
      derivedAt: new Date().toISOString(),
    };

    return {
      success: true,
      bodySpec,
      diagnostics: {
        elapsedMs: Date.now() - started,
        mappingDistance: mapping.distance,
        runnerUpBucketId: mapping.alternatives[0]?.mannequinBucketId ?? null,
        poseQuality: analysis.poseQuality,
        segmentationQuality: analysis.segmentationQuality,
        framingEvidence: analysis.framingEvidence,
      },
    };
  } finally {
    imageBuffer.fill(0);
    if (!Buffer.isBuffer(input.photoBase64)) loadedImageBuffer.fill(0);
  }
}

export { runMediaPipe };
