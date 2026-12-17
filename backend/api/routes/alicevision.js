/**
 * AliceVision Integration Routes
 * 
 * Routes for the AliceVision Python microservice
 * Provides enhanced keyframe selection, segmentation, and lighting normalization
 */

import express from "express";
import axios from "axios";
import fs from "fs";
import os from "os";
import path from "path";
import multer from "multer";
import FormData from "form-data";
import { authenticateToken } from "../middleware/auth.js";
import { aiLimiter } from "../middleware/rateLimit.js";
import logger from "../utils/logger.js";

const router = express.Router();

// AliceVision service URL (environment variable or default)
const ALICEVISION_URL = process.env.ALICEVISION_URL || "http://localhost:5050";

const ALLOWED_DIGITIZE_MODES = new Set(["auto", "hybrid", "vlm", "local"]);
const ALLOWED_VIDEO_EXTENSIONS = new Set([".mp4", ".mov", ".m4v", ".webm", ".avi", ".mkv"]);
const MAX_FRAME_CHARS = 10_000_000;
const MAX_FRAMES_PER_REQUEST = 36;

const videoUploadDir = path.join(os.tmpdir(), "alicevision-video-uploads");
const videoUpload = multer({
    storage: multer.diskStorage({
        destination: (_req, _file, cb) => {
            try {
                fs.mkdirSync(videoUploadDir, { recursive: true });
                cb(null, videoUploadDir);
            } catch (err) {
                cb(err);
            }
        },
        filename: (_req, file, cb) => {
            const ext = path.extname(file?.originalname || "").toLowerCase();
            const safeExt = ALLOWED_VIDEO_EXTENSIONS.has(ext) ? ext : ".mp4";
            cb(null, `upload_${Date.now()}_${Math.random().toString(36).slice(2, 8)}${safeExt}`);
        },
    }),
    limits: { fileSize: 150 * 1024 * 1024 },
});

const maybeVideoUpload = (req, res, next) => {
    const contentType = String(req.headers?.["content-type"] || "").toLowerCase();
    if (contentType.includes("multipart/form-data")) {
        return videoUpload.fields([
            { name: "video", maxCount: 1 },
            { name: "file", maxCount: 1 },
        ])(req, res, (err) => {
            if (err) {
                return res.status(400).json({ error: err.message || "Invalid video upload" });
            }
            return next();
        });
    }
    return next();
};

const cleanupUploadedFile = async (uploadedFile) => {
    if (uploadedFile?.path) {
        try {
            await fs.promises.unlink(uploadedFile.path);
        } catch {
            // Ignore already-deleted temp files
        }
    }
};

const parseOptionalMaxKeyframes = (raw) => {
    if (raw === undefined || raw === null || raw === "") {
        return { valid: true, value: undefined };
    }
    const num = typeof raw === "number" ? raw : Number(String(raw).trim());
    if (!Number.isInteger(num) || num < 1 || num > MAX_FRAMES_PER_REQUEST) {
        return { valid: false, value: undefined };
    }
    return { valid: true, value: num };
};

const parseOptionalBoolean = (raw) => {
    if (raw === undefined || raw === null || raw === "") return undefined;
    if (typeof raw === "boolean") return raw;
    const norm = String(raw).trim().toLowerCase();
    if (norm === "true" || norm === "1" || norm === "yes") return true;
    if (norm === "false" || norm === "0" || norm === "no") return false;
    return undefined;
};

/**
 * Helper function to call AliceVision service
 */
const callAliceVision = async (endpoint, data, timeout = 60000) => {
    try {
        const response = await axios.post(`${ALICEVISION_URL}${endpoint}`, data, {
            timeout,
            headers: { "Content-Type": "application/json" }
        });
        return response.data;
    } catch (error) {
        logger.error(`AliceVision ${endpoint} error:`, error.message);
        if (error.response) {
            const err = new Error(error.response.data?.detail || error.response.data?.error || error.message);
            err.statusCode = error.response.status;
            throw err;
        }
        throw error;
    }
};

// ============================================
// KEYFRAME SELECTION
// ============================================

/**
 * POST /alicevision/keyframe
 * Select the best frame from video frames
 */
router.post("/keyframe", authenticateToken, async (req, res) => {
    try {
        const { frames, sharpness_weight, blur_penalty, centering_weight } = req.body;

        if (!frames || !Array.isArray(frames) || frames.length === 0) {
            return res.status(400).json({ error: "Frames array is required" });
        }

        logger.info(`Selecting best frame from ${frames.length} frames...`, null, 'alicevision');

        const result = await callAliceVision("/keyframe", {
            frames,
            sharpness_weight: sharpness_weight || 0.4,
            blur_penalty: blur_penalty || 0.3,
            centering_weight: centering_weight || 0.2
        });

        logger.info(`Best frame: ${result.bestFrameIndex}`, null, 'alicevision');

        res.json(result);
    } catch (error) {
        logger.error("Keyframe selection error:", error.message);
        res.status(500).json({ error: error.message });
    }
});

// ============================================
// CLOTHING SEGMENTATION
// ============================================

/**
 * POST /alicevision/segment
 * Segment clothing from an image with edge refinement
 */
router.post("/segment", authenticateToken, async (req, res) => {
    try {
        const { image, add_white_background } = req.body;

        if (!image) {
            return res.status(400).json({ error: "Image is required" });
        }

        logger.info('Segmenting clothing from image...', null, 'alicevision');

        const result = await callAliceVision("/segment", {
            image,
            add_white_background: add_white_background !== false
        });

        logger.info(`Segmentation complete (confidence: ${result.confidence})`, null, 'alicevision');

        res.json(result);
    } catch (error) {
        logger.error("Segmentation error:", error.message);
        res.status(500).json({ error: error.message });
    }
});

// ============================================
// LIGHTING NORMALIZATION
// ============================================

/**
 * POST /alicevision/lighting
 * Normalize image lighting for catalog-quality photos
 */
router.post("/lighting", authenticateToken, async (req, res) => {
    try {
        const { image, target_brightness, target_temperature, add_vignette } = req.body;

        if (!image) {
            return res.status(400).json({ error: "Image is required" });
        }

        logger.info('Normalizing image lighting...', null, 'alicevision');

        const result = await callAliceVision("/lighting", {
            image,
            target_brightness: target_brightness || 0.55,
            target_temperature: target_temperature || 6000,
            add_vignette: add_vignette || false
        });

        logger.info('Lighting normalization complete', null, 'alicevision');

        res.json(result);
    } catch (error) {
        logger.error("Lighting normalization error:", error.message);
        res.status(500).json({ error: error.message });
    }
});

// ============================================
// FULL PROCESSING PIPELINE
// ============================================

/**
 * POST /alicevision/process
 * Full pipeline: keyframe → segmentation → lighting
 */
router.post("/process", authenticateToken, aiLimiter, async (req, res) => {
    try {
        const {
            frames,
            add_white_background,
            normalize_lighting,
            target_brightness,
            target_temperature
        } = req.body;

        if (!frames || !Array.isArray(frames) || frames.length === 0) {
            return res.status(400).json({ error: "Frames array is required" });
        }

        logger.info(`Running full AliceVision pipeline on ${frames.length} frames...`, null, 'alicevision');

        const result = await callAliceVision("/process", {
            frames,
            add_white_background: add_white_background !== false,
            normalize_lighting: normalize_lighting !== false,
            target_brightness: target_brightness || 0.55,
            target_temperature: target_temperature || 6000
        }, 120000); // 2 minute timeout for full pipeline

        logger.info(`Full pipeline complete: ${result.processingSteps.join(" → ")}`, null, 'alicevision');

        res.json(result);
    } catch (error) {
        logger.error("Full pipeline error:", error.message);
        res.status(500).json({ error: error.message });
    }
});

// ============================================
// CLOTHING DETECTION (NO OpenAI/Gemini needed!)
// ============================================

/**
 * POST /alicevision/analyze
 * Local AI clothing detection - uses SegFormer + attribute extraction
 * No external API keys required!
 */
router.post("/analyze", authenticateToken, async (req, res) => {
    try {
        const { frames } = req.body;

        if (!frames || !Array.isArray(frames) || frames.length === 0) {
            return res.status(400).json({ error: "Frames array is required" });
        }

        logger.info(`Local AI analyzing ${frames.length} frames...`, null, 'alicevision');

        // Use first frame for analysis
        const image = frames[0].replace(/^data:image\/\w+;base64,/, '');

        // Call AliceVision segment endpoint to detect clothing items
        const segResult = await callAliceVision("/segment", {
            image,
            add_white_background: false,
            use_advanced: true
        });

        // Map SegFormer items to our format
        const detectedItems = [];

        if (segResult.items && segResult.items.length > 0) {
            for (const item of segResult.items) {
                detectedItems.push({
                    itemType: item.category || "Clothing Item",
                    color: "Detected",
                    style: "Casual",
                    description: `${item.category} detected with ${Math.round(item.confidence * 100)}% confidence`,
                    position: getPosition(item.category),
                    confidence: Math.round(item.confidence * 100)
                });
            }
        } else {
            // Fallback: create basic item from segmentation confidence
            detectedItems.push({
                itemType: "Clothing Item",
                color: "Unknown",
                style: "Casual",
                description: "Clothing detected in frame",
                position: "upper",
                confidence: Math.round((segResult.confidence || 0.7) * 100)
            });
        }

        logger.info(`Local AI detected ${detectedItems.length} items`, null, 'alicevision');

        res.json({
            detectedItems,
            source: "alicevision-local",
            segmentationConfidence: segResult.confidence
        });
    } catch (error) {
        logger.error("Local AI analysis error:", error.message);
        res.status(500).json({ error: error.message });
    }
});

// Helper to map clothing category to body position
function getPosition(category) {
    const upper = ["shirt", "blouse", "sweater", "jacket", "coat", "top", "t-shirt", "hoodie", "upper-clothes"];
    const lower = ["pants", "jeans", "shorts", "skirt", "trousers"];
    const full = ["dress", "jumpsuit", "romper"];
    const feet = ["shoes", "boots", "sneakers", "sandals"];

    const cat = (category || "").toLowerCase();
    if (upper.some(u => cat.includes(u))) return "upper";
    if (lower.some(l => cat.includes(l))) return "lower";
    if (full.some(f => cat.includes(f))) return "full";
    if (feet.some(f => cat.includes(f))) return "feet";
    return "upper";
}

// ============================================
// VIDEO TIMELINE ANALYSIS
// ============================================

/**
 * POST /alicevision/analyze-video-timeline
 * Analyze video and detect outfit changes
 */
router.post("/analyze-video-timeline", authenticateToken, aiLimiter, async (req, res) => {
    try {
        const { frames, detect_outfit_changes, min_agreement } = req.body;

        if (!frames || !Array.isArray(frames) || frames.length < 2) {
            return res.status(400).json({ error: "At least 2 frames required" });
        }

        logger.info(`Timeline analysis: ${frames.length} frames...`, null, 'alicevision');

        const result = await callAliceVision("/analyze-video-timeline", {
            frames,
            detect_outfit_changes: detect_outfit_changes !== false,
            min_agreement: min_agreement || 0.5
        }, 180000);

        logger.info(`Timeline complete: ${result.items?.length || 0} items, ${result.outfits?.length || 0} outfits`, null, 'alicevision');

        res.json(result);
    } catch (error) {
        logger.error("Timeline analysis error:", error.message);
        res.status(500).json({ error: error.message });
    }
});

// ============================================
// ENSEMBLE DETECTION (Best Accuracy)
// ============================================

/**
 * POST /alicevision/detect-ensemble
 * Multi-model ensemble detection for maximum accuracy
 */
router.post("/detect-ensemble", authenticateToken, aiLimiter, async (req, res) => {
    try {
        const { image } = req.body;

        if (!image) {
            return res.status(400).json({ error: "Image is required" });
        }

        logger.info('Running ensemble detection...', null, 'alicevision');

        const result = await callAliceVision("/detect-ensemble", {
            image
        }, 90000);

        logger.info(`Ensemble: ${result.items?.length || 0} items detected`, null, 'alicevision');

        res.json(result);
    } catch (error) {
        logger.error("Ensemble detection error:", error.message);
        res.status(500).json({ error: error.message });
    }
});

// ============================================
// MULTI-FRAME SEGMENTATION
// ============================================

/**
 * POST /alicevision/segment-multi-frame
 * Analyze multiple frames with temporal voting
 */
router.post("/segment-multi-frame", authenticateToken, aiLimiter, async (req, res) => {
    try {
        const { frames, min_agreement } = req.body;

        if (!frames || !Array.isArray(frames) || frames.length < 2) {
            return res.status(400).json({ error: "At least 2 frames required" });
        }

        logger.info(`Multi-frame segmentation: ${frames.length} frames...`, null, 'alicevision');

        const result = await callAliceVision("/segment-multi-frame", {
            frames,
            min_agreement: min_agreement || 0.5
        }, 120000);

        logger.info(`Multi-frame: ${result.items?.length || 0} items from ${result.framesAnalyzed} frames`, null, 'alicevision');

        res.json(result);
    } catch (error) {
        logger.error("Multi-frame error:", error.message);
        res.status(500).json({ error: error.message });
    }
});

// ============================================
// OUTFIT RECOMMENDATIONS
// ============================================

/**
 * POST /alicevision/outfit/recommend
 * AI-powered outfit recommendations
 */
router.post("/outfit/recommend", authenticateToken, async (req, res) => {
    try {
        const { wardrobe_items, occasion, weather, preferences, max_outfits } = req.body;

        if (!wardrobe_items || !Array.isArray(wardrobe_items)) {
            return res.status(400).json({ error: "Wardrobe items required" });
        }

        logger.info(`Generating outfit for: ${occasion}`, null, 'alicevision');

        const result = await callAliceVision("/outfit/recommend", {
            wardrobe_items,
            occasion: occasion || "casual",
            weather,
            preferences,
            max_outfits: max_outfits || 3
        }, 60000);

        logger.info(`Generated ${result.outfits?.length || 0} outfit recommendations`, null, 'alicevision');

        res.json(result);
    } catch (error) {
        logger.error("Outfit recommendation error:", error.message);
        res.status(500).json({ error: error.message });
    }
});

// ============================================
// AI STYLIST CHAT
// ============================================

/**
 * POST /alicevision/outfit/chat
 * Conversational AI stylist
 */
router.post("/outfit/chat", authenticateToken, async (req, res) => {
    try {
        const { message, wardrobe_items, conversation_history, context } = req.body;

        if (!message) {
            return res.status(400).json({ error: "Message is required" });
        }

        logger.info(`Stylist chat: ${message.slice(0, 50)}...`, null, 'alicevision');

        const result = await callAliceVision("/outfit/chat", {
            message,
            wardrobe_items,
            conversation_history,
            context
        }, 30000);

        logger.info('Chat response generated', null, 'alicevision');

        res.json(result);
    } catch (error) {
        logger.error("Chat error:", error.message);
        res.status(500).json({ error: error.message });
    }
});

// ============================================
// WARDROBE SEMANTIC SEARCH
// ============================================

/**
 * POST /alicevision/wardrobe/search
 * Natural language wardrobe search
 */
router.post("/wardrobe/search", authenticateToken, async (req, res) => {
    try {
        const { query, wardrobe_items, top_k } = req.body;

        if (!query) {
            return res.status(400).json({ error: "Query is required" });
        }

        logger.info(`Wardrobe search: ${query}`, null, 'alicevision');

        const result = await callAliceVision("/wardrobe/search", {
            query,
            wardrobe_items,
            top_k: top_k || 5
        }, 15000);

        logger.info(`Found ${result.results?.length || 0} matching items`, null, 'alicevision');

        res.json(result);
    } catch (error) {
        logger.error("Search error:", error.message);
        res.status(500).json({ error: error.message });
    }
});

// ============================================
// FULL-VIDEO WARDROBE DIGITIZATION
// ============================================

/**
 * POST /alicevision/digitize-video
 * Digitize all unique garments from a closet walkthrough video.
 * Supports either multipart/form-data upload ("video" or "file" field)
 * or JSON {"videoPath": "...", "mode": "auto|hybrid|vlm|local", "maxKeyframes": 24}.
 */
router.post("/digitize-video", authenticateToken, aiLimiter, maybeVideoUpload, async (req, res) => {
    const uploadedFile = req.file || req.files?.video?.[0] || req.files?.file?.[0] || null;
    try {
        const body = req.body && typeof req.body === "object" ? req.body : {};
        const mode = body.mode !== undefined ? String(body.mode).trim().toLowerCase() : "auto";
        if (!ALLOWED_DIGITIZE_MODES.has(mode)) {
            return res.status(400).json({ error: "Invalid mode; expected auto, hybrid, vlm, or local" });
        }

        const maxKfParsed = parseOptionalMaxKeyframes(body.maxKeyframes ?? body.max_keyframes);
        if (!maxKfParsed.valid) {
            return res.status(400).json({ error: `maxKeyframes must be an integer between 1 and ${MAX_FRAMES_PER_REQUEST}` });
        }

        const useGroundingDino = parseOptionalBoolean(body.useGroundingDino ?? body.use_grounding_dino);
        const preferRembg = parseOptionalBoolean(body.preferRembg ?? body.prefer_rembg);

        if (uploadedFile) {
            if (uploadedFile.size === 0 || (uploadedFile.buffer && uploadedFile.buffer.length === 0)) {
                return res.status(400).json({ error: "Uploaded video file is empty" });
            }

            const form = new FormData();
            const filePayload = uploadedFile.buffer
                ? uploadedFile.buffer
                : fs.createReadStream(uploadedFile.path);
            form.append("video", filePayload, {
                filename: uploadedFile.originalname || "wardrobe.mp4",
                contentType: uploadedFile.mimetype || "video/mp4",
            });
            form.append("mode", mode);
            if (maxKfParsed.value !== undefined) {
                form.append("maxKeyframes", String(maxKfParsed.value));
            }
            if (useGroundingDino !== undefined) {
                form.append("useGroundingDino", String(useGroundingDino));
            }
            if (preferRembg !== undefined) {
                form.append("preferRembg", String(preferRembg));
            }

            logger.info(`Digitizing uploaded wardrobe video (${uploadedFile.originalname || "upload"}, mode=${mode})...`, null, 'alicevision');

            try {
                const response = await axios.post(`${ALICEVISION_URL}/digitize-video`, form, {
                    timeout: 180000,
                    headers: form.getHeaders(),
                    maxBodyLength: Infinity,
                    maxContentLength: Infinity,
                });
                return res.json(response.data);
            } catch (upstreamErr) {
                logger.error("AliceVision /digitize-video upload error:", upstreamErr.message);
                const status = upstreamErr.response?.status >= 400 && upstreamErr.response?.status < 500
                    ? upstreamErr.response.status
                    : 500;
                const message = upstreamErr.response?.data?.detail || upstreamErr.response?.data?.error || upstreamErr.message;
                return res.status(status).json({ error: message });
            }
        }

        const videoPath = body.videoPath ?? body.video_path;
        if (typeof videoPath !== "string" || !videoPath.trim() || videoPath.includes("\0") || videoPath.length > 2048) {
            return res.status(400).json({ error: "Either a multipart video upload or a valid videoPath string is required" });
        }

        logger.info(`Digitizing wardrobe video path (mode=${mode})...`, null, 'alicevision');

        const payload = {
            videoPath: videoPath.trim(),
            mode,
            ...(maxKfParsed.value !== undefined ? { maxKeyframes: maxKfParsed.value } : {}),
            ...(useGroundingDino !== undefined ? { useGroundingDino } : {}),
            ...(preferRembg !== undefined ? { preferRembg } : {}),
        };
        const result = await callAliceVision("/digitize-video", payload, 180000);
        return res.json(result);
    } catch (error) {
        logger.error("Digitize video error:", error.message);
        const status = error.statusCode >= 400 && error.statusCode < 500 ? error.statusCode : 500;
        return res.status(status).json({ error: error.message });
    } finally {
        await cleanupUploadedFile(uploadedFile);
    }
});

/**
 * POST /alicevision/digitize-frames
 * Digitize all unique garments from ordered base64 video frames.
 */
router.post("/digitize-frames", authenticateToken, aiLimiter, async (req, res) => {
    try {
        const body = req.body && typeof req.body === "object" ? req.body : {};
        const { frames, timestampsMs, mode: rawMode, maxKeyframes: rawMaxKf, useGroundingDino, preferRembg } = body;

        if (!Array.isArray(frames) || frames.length === 0 || frames.length > MAX_FRAMES_PER_REQUEST) {
            return res.status(400).json({
                error: `frames must be a non-empty array of 1 to ${MAX_FRAMES_PER_REQUEST} base64 strings`,
            });
        }

        for (let i = 0; i < frames.length; i++) {
            const f = frames[i];
            if (typeof f !== "string" || !f.trim() || f.length > MAX_FRAME_CHARS) {
                return res.status(400).json({
                    error: `frames[${i}] must be a non-empty base64 string under ${MAX_FRAME_CHARS} chars`,
                });
            }
        }

        if (timestampsMs !== undefined) {
            if (
                !Array.isArray(timestampsMs) ||
                timestampsMs.length !== frames.length ||
                !timestampsMs.every((t) => typeof t === "number" && Number.isFinite(t) && t >= 0)
            ) {
                return res.status(400).json({
                    error: "timestampsMs must match frames length and contain finite non-negative numbers",
                });
            }
        }

        const mode = rawMode !== undefined ? String(rawMode).trim().toLowerCase() : "auto";
        if (!ALLOWED_DIGITIZE_MODES.has(mode)) {
            return res.status(400).json({ error: "Invalid mode; expected auto, hybrid, vlm, or local" });
        }

        const maxKfParsed = parseOptionalMaxKeyframes(rawMaxKf);
        if (!maxKfParsed.valid) {
            return res.status(400).json({ error: `maxKeyframes must be an integer between 1 and ${MAX_FRAMES_PER_REQUEST}` });
        }

        logger.info(`Digitizing ${frames.length} wardrobe frames (mode=${mode})...`, null, 'alicevision');

        const payload = {
            frames,
            mode,
            ...(timestampsMs !== undefined ? { timestampsMs } : {}),
            ...(maxKfParsed.value !== undefined ? { maxKeyframes: maxKfParsed.value } : {}),
            ...(typeof useGroundingDino === "boolean" ? { useGroundingDino } : {}),
            ...(typeof preferRembg === "boolean" ? { preferRembg } : {}),
        };

        const result = await callAliceVision("/digitize-frames", payload, 180000);
        return res.json(result);
    } catch (error) {
        logger.error("Digitize frames error:", error.message);
        const status = error.statusCode >= 400 && error.statusCode < 500 ? error.statusCode : 500;
        return res.status(status).json({ error: error.message });
    }
});

// ============================================
// HEALTH CHECK
// ============================================

/**
 * GET /alicevision/health
 * Check if AliceVision service is available
 */
router.get("/health", async (req, res) => {
    try {
        const response = await axios.get(`${ALICEVISION_URL}/health`, { timeout: 5000 });
        res.json({
            status: "connected",
            alicevision: response.data,
            endpoints: [
                "/alicevision/digitize-video",
                "/alicevision/digitize-frames",
                "/alicevision/keyframe",
                "/alicevision/segment",
                "/alicevision/lighting",
                "/alicevision/process",
                "/alicevision/analyze",
                "/alicevision/analyze-video-timeline",
                "/alicevision/detect-ensemble",
                "/alicevision/segment-multi-frame",
                "/alicevision/outfit/recommend",
                "/alicevision/outfit/chat",
                "/alicevision/wardrobe/search"
            ]
        });
    } catch (error) {
        res.status(503).json({
            status: "disconnected",
            error: error.message,
            help: "Start the AliceVision service with: docker-compose up -d"
        });
    }
});

export default router;
