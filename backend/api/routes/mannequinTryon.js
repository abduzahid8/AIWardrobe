/**
 * Mannequin Derivation & Multi-Item Try-On Express Routes (R1, R2, R3)
 *
 * Routes:
 *   POST /api/mannequin/derive  — Derive MannequinSpec from user photo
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
import { body } from 'express-validator';
import { handleValidationErrors } from '../middleware/validators.js';
import { requireTier as defaultRequireTier } from '../middleware/subscriptionGuard.js';
import logger from '../utils/logger.js';

const VALID_GENDERS = ['male', 'female', 'other', 'prefer_not_to_say'];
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

async function getDefaultAiRouter() {
  try {
    const mod = await import('../services/ai/index.js');
    return mod.default;
  } catch {
    return null;
  }
}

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
  body('gender')
    .optional()
    .isIn(VALID_GENDERS)
    .withMessage('Invalid gender option'),
  body('useVlmRefinement')
    .optional()
    .isBoolean()
    .withMessage('useVlmRefinement must be boolean'),
  body().custom((value) => {
    if (!value?.photoBase64 && !value?.photoUrl) {
      throw new Error('Either photoBase64 or photoUrl is required');
    }
    return true;
  }),
  handleValidationErrors,
];

const validateRender = [
  body('mannequinSpec').isObject().withMessage('mannequinSpec object is required'),
  body('mannequinSpec.schemaVersion')
    .equals('mannequin-spec/v1')
    .withMessage('mannequinSpec.schemaVersion must be mannequin-spec/v1'),
  body('mannequinSpec.landmarks').isObject().withMessage('mannequinSpec.landmarks is required'),
  body('mannequinSpec.proportions').isObject().withMessage('mannequinSpec.proportions is required'),
  body('garments')
    .isArray({ min: 1, max: 6 })
    .withMessage('garments must be an array of 1..6 items'),
  body('garments.*.id').isString().notEmpty().withMessage('Each garment must have an id'),
  body('garments.*.slot').isIn(VALID_SLOTS).withMessage('Invalid garment slot'),
  body('garments.*.imageUri')
    .isString()
    .isLength({ min: 4, max: MAX_PHOTO_STRING_LEN })
    .withMessage('Each garment must have an imageUri'),
  body('garments.*.fitIntent').optional().isIn(VALID_FIT_INTENTS),
  body('garments.*.tuckPolicy').optional().isIn(VALID_TUCK_POLICIES),
  body('outputWidth').optional().isInt({ min: 256, max: 1024 }),
  body('outputHeight').optional().isInt({ min: 256, max: 1365 }),
  body('includePlacements').optional().isBoolean(),
  handleValidationErrors,
];

const validateLegacyTryOn = [
  body('human_image')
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
  const derive = deps.deriveMannequinFromPhoto;
  const render = deps.renderMultiGarmentTryOn;

  const mannequinLimiter = deps.mannequinLimiter || createLimiter(20, 'Mannequin derivation rate limit exceeded.');
  const tryonLimiter = deps.tryonLimiter || createLimiter(10, 'Try-on render rate limit exceeded.');

  /**
   * POST /api/mannequin/derive
   * Derive a MannequinSpec from a user-uploaded photo.
   */
  router.post(
    '/api/mannequin/derive',
    authenticate,
    mannequinLimiter,
    validateDerive,
    async (req, res) => {
      try {
        if (!derive) {
          return res.status(503).json({
            success: false,
            error: 'The legacy mannequin derivation service has been retired.',
            code: 'MANNEQUIN_PROVIDER_UNAVAILABLE',
          });
        }
        const { photoBase64, photoUrl, heightCm, gender, useVlmRefinement } = req.body;
        const aiRouter =
          useVlmRefinement !== false
            ? deps.aiRouter || (await getDefaultAiRouter())
            : null;

        const result = await derive(
          {
            photoBase64,
            photoUrl,
            heightCm: heightCm !== undefined ? Number(heightCm) : undefined,
            gender,
            useVlmRefinement,
          },
          {
            allowLocalFiles: false,
            aiRouter,
            fetchImpl: deps.fetchImpl,
            dnsLookup: deps.dnsLookup,
          }
        );

        logger.info(
          `mannequin.derive ok cached=${result.cached} elapsedMs=${result.elapsedMs} bodyType=${result.mannequinSpec.bodyType} framing=${result.mannequinSpec.pose.framing}`
        );

        return res.json(result);
      } catch (err) {
        return handleServiceError(res, err, 'Failed to derive mannequin specification');
      }
    }
  );

  /**
   * POST /api/tryon/render
   * Composite 1..6 garments onto a derived MannequinSpec.
   */
  router.post(
    '/api/tryon/render',
    authenticate,
    tryonLimiter,
    requireTier('premium'),
    validateRender,
    async (req, res) => {
      try {
        if (!render) {
          return res.status(503).json({
            success: false,
            error: 'The legacy mannequin renderer has been retired.',
            code: 'TRYON_PROVIDER_UNAVAILABLE',
          });
        }
        const result = await render(req.body, {
          allowLocalFiles: false,
          fetchImpl: deps.fetchImpl,
          dnsLookup: deps.dnsLookup,
        });

        logger.info(
          `tryon.render ok items=${req.body.garments.length} elapsedMs=${result.diagnostics.timingsMs.total} slots=${result.zOrder.join(',')}`
        );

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
        if (!derive || !render) {
          return res.status(503).json({
            success: false,
            error: 'The legacy virtual try-on service has been retired.',
            code: 'TRYON_PROVIDER_UNAVAILABLE',
          });
        }
        const { human_image, garment_image, garment_type, description } = req.body;
        const derived = await derive(
          { photoBase64: normalizeLegacyImageInput(human_image) },
          {
            allowLocalFiles: false,
            fetchImpl: deps.fetchImpl,
            dnsLookup: deps.dnsLookup,
          }
        );

        const slot = mapLegacyGarmentType(garment_type);
        const renderResult = await render(
          {
            mannequinSpec: derived.mannequinSpec,
            garments: [
              {
                id: 'legacy-garment-1',
                name: description || 'garment',
                slot,
                imageUri: normalizeLegacyImageInput(garment_image),
              },
            ],
          },
          {
            allowLocalFiles: false,
            fetchImpl: deps.fetchImpl,
            dnsLookup: deps.dnsLookup,
          }
        );

        return res.json({
          success: true,
          image: renderResult.resultImage,
          resultUrl: renderResult.resultImage,
          mannequinSpec: derived.mannequinSpec,
          methodUsed: 'mannequin_composite_v1',
          processingTimeMs: Date.now() - t0,
        });
      } catch (err) {
        return handleServiceError(res, err, 'Virtual try-on failed');
      }
    }
  );

  return router;
}

export default createMannequinTryonRouter();
