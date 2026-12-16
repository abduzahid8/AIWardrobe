/**
 * Mannequin Derivation & Multi-Item Try-On Express Routes (R1, R2, R3)
 *
 * Routes:
 *   POST /api/mannequin/derive  — Derive BodySpec3D from a consented user photo
 *   POST /api/tryon/render      — Render multi-garment outfit on MannequinSpec
 *   POST /try-on                — Legacy compatibility endpoint for scanService.virtualTryOn
 *
 * Security:
 *   - Requires Supabase JWT (authenticateToken)
 *   - Per-user rate limits (mannequinLimiter: 20/min, tryonLimiter: 10/min)
 *   - Paid entitlement enforced on render / try-on (requireTier('premium'), trial-aware)
 *   - SSRF-guarded image loading (allowLocalFiles is always false on HTTP routes)
 *   - Privacy-safe logging (never logs photoBase64, URLs, or raw measurements)
 */

import express from 'express';
import rateLimit, { ipKeyGenerator } from 'express-rate-limit';
import { body, validationResult } from 'express-validator';
import sharp from 'sharp';
import { loadSafeImageBuffer } from '../services/imageSecurity.js';
import { requireTier as defaultRequireTier } from '../middleware/subscriptionGuard.js';
import { deriveBodySpec3D } from '../services/stage1Deriver.js';
import { persistBodySpec3DToProfile } from '../services/bodyProfilePersistence.js';
import { createCloudflareTryonProxy } from '../services/cloudflareTryonProxy.js';
import logger from '../utils/logger.js';
import { isBodySpec3D, VALID_GENDER_MODELS } from '../../mannequin-stage1/bodySpec3d.js';

const VALID_SLOTS = ['top', 'layer', 'bottom', 'dress', 'shoes', 'accessory'];
const VALID_FIT_INTENTS = ['compression', 'slim', 'regular', 'relaxed', 'oversized'];
const VALID_TUCK_POLICIES = ['auto', 'tucked', 'untucked'];

const MAX_PHOTO_STRING_LEN = 14 * 1024 * 1024; // ~10 MB binary in base64

const userOrIp = (req) => (req.user?.id ? `u:${req.user.id}` : ipKeyGenerator(req));

function createLimiter(max, message) {
  return rateLimit({
    windowMs: 60 * 1000,
    max,
    validate: { xForwardedForHeader: false, default: false },
    keyGenerator: userOrIp,
    message: { error: message, retryAfter: 60 },
    standardHeaders: true,
    legacyHeaders: false,
  });
}

const defaultAuthMiddleware = async (req, res, next) => {
  try {
    const { authenticateToken } = await import('../middleware/auth.js');
    return authenticateToken(req, res, next);
  } catch (err) {
    logger.error('Auth middleware load failed:', err.message);
    return res.status(500).json({ error: 'Authentication unavailable', code: 'AUTH_ERROR' });
  }
};

function mapLegacyGarmentType(garmentType) {
  switch (String(garmentType || 'upper_body').toLowerCase()) {
    case 'lower_body':
    case 'bottom':
    case 'pants':
      return 'bottom';
    case 'dresses':
    case 'dress':
      return 'dress';
    case 'shoes':
    case 'footwear':
      return 'shoes';
    case 'layer':
    case 'outerwear':
      return 'layer';
    default:
      return 'top';
  }
}

function normalizeLegacyImageInput(raw) {
  if (typeof raw !== 'string') return '';
  const trimmed = raw.trim();
  if (trimmed.startsWith('data:') || /^https?:\/\//i.test(trimmed)) {
    return trimmed;
  }
  if (/^[A-Za-z0-9+/=\s]{16,}$/.test(trimmed)) {
    const clean = trimmed.replace(/\s+/g, '');
    const mime = clean.startsWith('/9j/') ? 'image/jpeg' : 'image/png';
    return `data:${mime};base64,${clean}`;
  }
  return trimmed;
}

function handleServiceError(res, err, fallbackMsg) {
  const status = Number.isInteger(err?.statusCode) ? err.statusCode : 500;
  const code = err?.code || (status === 500 ? 'internal_error' : 'request_failed');
  if (status >= 500) {
    logger.error(`${fallbackMsg} [${code}]:`, err?.message || 'error');
  } else {
    logger.warn(`${fallbackMsg} [${code}] status=${status}`);
  }
  return res.status(status).json({
    success: false,
    error: status >= 500 ? fallbackMsg : err.message,
    code,
  });
}

// Never include rejected image data, profile fields, or signed URLs in errors.
function handleValidationErrors(req, res, next) {
  const errors = validationResult(req);
  if (errors.isEmpty()) return next();
  return res.status(400).json({
    error: 'Validation failed',
    details: errors.array().map(({ path, msg }) => ({ field: path, message: msg })),
  });
}

const validateDerive = [
  body('photoBase64')
    .optional()
    .isString()
    .isLength({ min: 8, max: MAX_PHOTO_STRING_LEN })
    .withMessage('photoBase64 must be a valid base64 image within 10MB'),
  body('photoUrl')
    .optional()
    .isString()
    .isLength({ min: 8, max: 4096 })
    .withMessage('photoUrl must be a valid HTTPS URL'),
  body('heightCm')
    .optional()
    .isFloat({ min: 80, max: 250 })
    .withMessage('heightCm must be 80-250 cm'),
  body('genderModel')
    .isIn(VALID_GENDER_MODELS)
    .withMessage('genderModel must be explicitly selected as male or female'),
  body('photoProcessingConsent')
    .custom((value) => value === true)
    .withMessage('Explicit photoProcessingConsent is required'),
  body('useVlmRefinement')
    .optional()
    .custom((value) => typeof value === 'boolean')
    .withMessage('useVlmRefinement must be boolean'),
  body('bodyProfileId')
    .optional()
    .isUUID()
    .withMessage('bodyProfileId must be a UUID'),
  body().custom((value) => {
    if (!value?.photoBase64 && !value?.photoUrl) {
      throw new Error('Either photoBase64 or photoUrl is required');
    }
    return true;
  }),
  handleValidationErrors,
];

const validateRender = [
  body().custom((value) => {
    const spec = value?.mannequinSpec;
    const legacySpec =
      spec?.schemaVersion === 'mannequin-spec/v1' &&
      spec.landmarks &&
      typeof spec.landmarks === 'object' &&
      spec.proportions &&
      typeof spec.proportions === 'object';
    const bodySpec = isBodySpec3D(spec);
    const bucketId =
      value?.mannequinBucketId ||
      spec?.mannequinBucketId ||
      spec?.bucketId;
    const directBucket = typeof bucketId === 'string' && /^[mf]_h[0-2]_sh[0-2]_wt[0-2]_b[0-3]$/.test(bucketId);
    if (!legacySpec && !bodySpec && !directBucket) {
      throw new Error('A valid mannequinSpec or mannequinBucketId is required');
    }
    return true;
  }),
  body('garments')
    .isArray({ min: 1, max: 6 })
    .withMessage('garments must be an array of 1..6 items'),
  body('garments.*.id').isString().notEmpty().withMessage('Each garment must have an id'),
  body('garments.*.slot').optional().isIn(VALID_SLOTS).withMessage('Invalid garment slot'),
  body('garments.*.category')
    .optional()
    .isIn(['bottoms', 'tops', 'one-pieces'])
    .withMessage('Invalid garment category'),
  body('garments.*.imageUri')
    .optional()
    .isString()
    .isLength({ min: 4, max: MAX_PHOTO_STRING_LEN })
    .withMessage('Each garment must have an imageUri'),
  body('garments.*.imageUrl')
    .optional()
    .isString()
    .isLength({ min: 8, max: 4096 })
    .withMessage('Each garment must have an imageUrl'),
  body('garments').custom((garments) => {
    if (
      !Array.isArray(garments) ||
      garments.some(
        (garment) =>
          (!garment?.slot && !garment?.category) ||
          (!garment?.imageUri && !garment?.imageUrl),
      )
    ) {
      throw new Error('Each garment must have a slot or category and an image URL');
    }
    return true;
  }),
  body('garments.*.fitIntent').optional().isIn(VALID_FIT_INTENTS),
  body('garments.*.tuckPolicy').optional().isIn(VALID_TUCK_POLICIES),
  body('outputWidth').optional().isInt({ min: 256, max: 1024 }),
  body('outputHeight').optional().isInt({ min: 256, max: 1365 }),
  body('includePlacements').optional().isBoolean(),
  handleValidationErrors,
];

const validateLegacyTryOn = [
  body('human_image')
    .optional()
    .isString()
    .isLength({ min: 8, max: MAX_PHOTO_STRING_LEN })
    .withMessage('human_image is required'),
  body('garment_image')
    .isString()
    .isLength({ min: 8, max: MAX_PHOTO_STRING_LEN })
    .withMessage('garment_image is required'),
  body('garment_type')
    .optional()
    .isIn(['upper_body', 'lower_body', 'dresses', 'shoes', 'top', 'bottom', 'dress', 'layer'])
    .withMessage('Invalid garment_type'),
  body('description').optional().isString().isLength({ max: 500 }),
  handleValidationErrors,
];

export function createMannequinTryonRouter(deps = {}) {
  const router = express.Router();
  const authenticate = deps.authenticateToken || defaultAuthMiddleware;
  const requireTier = deps.requireTier || defaultRequireTier;
  const deriveStage1 = deps.deriveBodySpec3D || deriveBodySpec3D;
  const render = deps.renderMultiGarmentTryOn;
  const renderViaWorker = deps.cloudflareTryonProxy || createCloudflareTryonProxy(deps);

  const mannequinLimiter = deps.mannequinLimiter || createLimiter(20, 'Mannequin derivation rate limit exceeded.');
  const tryonLimiter = deps.tryonLimiter || createLimiter(10, 'Try-on render rate limit exceeded.');

  /**
   * POST /api/mannequin/derive
   * Derive BodySpec3D from a user photo with explicit photo-processing consent.
   */
  router.post(
    '/api/mannequin/derive',
    authenticate,
    mannequinLimiter,
    validateDerive,
    async (req, res) => {
      try {
        const { photoBase64, photoUrl, heightCm, genderModel, useVlmRefinement, bodyProfileId } = req.body;
        const result = await deriveStage1(
          {
            photoBase64,
            photoUrl,
            heightCm: heightCm !== undefined ? Number(heightCm) : undefined,
            genderModel,
            useVlmRefinement: useVlmRefinement === true,
          },
          {
            allowLocalFiles: false,
            fetchImpl: deps.fetchImpl,
            dnsLookup: deps.dnsLookup,
            analyzeImage: deps.analyzeImage,
            workerOptions: deps.workerOptions,
            refineWithOpenRouter: deps.refineWithOpenRouter,
            buckets: deps.buckets,
          }
        );

        if (bodyProfileId) {
          let persistedProfile;
          if (deps.persistBodySpec3D) {
            persistedProfile = await deps.persistBodySpec3D({
              userId: req.user.id,
              profileId: bodyProfileId,
              bodySpec: result.bodySpec,
            });
          } else {
            let client = deps.supabase;
            if (!client) {
              const module = await import('../lib/supabase.js');
              client = module.supabase;
            }
            persistedProfile = await persistBodySpec3DToProfile(client, {
              userId: req.user.id,
              profileId: bodyProfileId,
              bodySpec: result.bodySpec,
            });
          }
          result.persistedProfileId = persistedProfile?.id || bodyProfileId;
        }

        logger.info(`mannequin.derive ok elapsedMs=${result.diagnostics?.elapsedMs ?? 'unknown'} bodyType=${result.bodySpec.bodyType} framing=${result.bodySpec.framing}`);

        return res.json(result);
      } catch (err) {
        return handleServiceError(res, err, 'Failed to derive mannequin specification');
      }
    }
  );

  router.post('/api/mannequin/resolve', authenticate, async (req, res) => {
    try {
      const result = await renderViaWorker(req.body, { authorization: req.headers.authorization, action: 'resolve' });
      return res.json(result);
    } catch (err) {
      return handleServiceError(res, err, 'Failed to resolve mannequin views');
    }
  });

  /**
   * POST /api/tryon/render
   * Translate legacy slots to the supported neural outfit passes.
   */
  router.post(
    '/api/tryon/render',
    authenticate,
    tryonLimiter,
    requireTier('premium'),
    validateRender,
    async (req, res) => {
      try {
        const result = await (render || renderViaWorker)(req.body, {
          allowLocalFiles: false,
          fetchImpl: deps.fetchImpl,
          dnsLookup: deps.dnsLookup,
          authorization: req.headers.authorization,
          idempotencyKey: req.get('idempotency-key'),
        });

        const elapsedMs = result.diagnostics?.timingsMs?.total ?? result.telemetry?.totalMs ?? 'unknown';
        logger.info(`tryon.render ok items=${req.body.garments.length} elapsedMs=${elapsedMs} cacheHit=${Boolean(result.cacheHit)}`);

        return res.json(result);
      } catch (err) {
        return handleServiceError(res, err, 'Failed to render multi-garment try-on');
      }
    }
  );

  /**
   * POST /try-on
   * Legacy compatibility endpoint for src/services/ai/scanService.ts virtualTryOn().
   */
  router.post(
    '/try-on',
    authenticate,
    tryonLimiter,
    requireTier('premium'),
    validateLegacyTryOn,
    async (req, res) => {
      const t0 = Date.now();
      try {
        const { human_image, garment_image, garment_type, genderModel, photoProcessingConsent } = req.body;
        if (photoProcessingConsent !== true) {
          return res.status(400).json({ error: 'Explicit photo consent required', code: 'CONSENT_REQUIRED' });
        }
        const slot = mapLegacyGarmentType(garment_type);
        if (slot === 'shoes') {
          return res.status(422).json({ error: 'Studio footwear is fixed', code: 'UNSUPPORTED_SLOT' });
        }
        const options = { allowLocalFiles: false, fetchImpl: deps.fetchImpl, dnsLookup: deps.dnsLookup };
        let spec = req.body.mannequinSpec;
        const bucket = req.body.mannequinBucketId || spec?.mannequinBucketId;
        if (!bucket) {
          if (!human_image || !VALID_GENDER_MODELS.includes(genderModel)) {
            return res.status(400).json({ error: 'Select a mannequin model or bucket', code: 'MODEL_REQUIRED' });
          }
          const photo = normalizeLegacyImageInput(human_image);
          const input = /^https?:/i.test(photo) ? { photoUrl: photo } : { photoBase64: photo };
          spec = (await deriveStage1({ ...input, genderModel }, options)).bodySpec;
        }
        let imageUri = normalizeLegacyImageInput(garment_image);
        if (imageUri.startsWith('data:')) {
          const bytes = await loadSafeImageBuffer(imageUri, options);
          try {
            const jpeg = await sharp(bytes, { limitInputPixels: 16777216 }).rotate()
              .resize(1024, 1024, { fit: 'inside', withoutEnlargement: true }).flatten({ background: 'white' })
              .jpeg({ quality: 92 }).toBuffer();
            imageUri = 'data:image/jpeg;base64,' + jpeg.toString('base64');
          } catch {
            return res.status(422).json({ error: 'Invalid garment image', code: 'INVALID_GARMENT' });
          } finally {
            bytes.fill(0);
          }
        }
        const result = await renderViaWorker({
          mannequinBucketId: bucket || spec.mannequinBucketId, photoProcessingConsent, requestId: req.body.requestId,
          garments: [{ id: 'legacy-garment-1', slot, imageUri, source: 'user' }],
        }, { authorization: req.headers.authorization, idempotencyKey: req.get('idempotency-key') });
        return res.json({ ...result, image: result.resultUrl, mannequinSpec: spec,
          methodUsed: 'fashn-vton-1.5', processingTimeMs: Date.now() - t0 });
      } catch (err) {
        return handleServiceError(res, err, 'Virtual try-on failed');
      }
    }
  );

  return router;
}

export default createMannequinTryonRouter();
