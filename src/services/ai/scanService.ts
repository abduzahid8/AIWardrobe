/**
 * Scan Service — Clothing analysis, video scanning, and virtual try-on.
 *
 * Handles:
 * - Single-image clothing analysis with local fallback
 * - Video frame analysis with temporal ensemble
 * - Ensemble detection for max accuracy
 * - Multi-frame segmentation with voting
 * - Virtual try-on via Replicate
 */

import axios from 'axios';
import Config from '../../config/env';
import { withRetry, handleAPIError, getAuthHeaders } from './shared';
import type {
    AIAnalysisResult,
    VirtualTryOnResult,
    VideoAnalysisResult,
    DetectedClothingItem,
} from './types';

const API_URL = Config.api.url;
const ALICEVISION_URL = Config.api.alicevisionUrl;
const TIMEOUT_MS = 60000;
const VIDEO_TIMEOUT_MS = 180000;

// ── Public API ──

export async function analyzeClothing(imageBase64: string): Promise<AIAnalysisResult[]> {
    return withRetry(async () => {
        try {
            const response = await axios.post(
                `${API_URL}/api/analyze-frames`,
                { frames: [imageBase64] },
                {
                    headers: await getAuthHeaders(),
                    timeout: TIMEOUT_MS,
                }
            );

            if (response.data.detectedItems?.length > 0) {
                return response.data.detectedItems;
            }

            return generateLocalAnalysis();
        } catch {
            return generateLocalAnalysis();
        }
    });
}

export function generateLocalAnalysis(): AIAnalysisResult[] {
    return [
        {
            itemType: 'Clothing Item',
            color: 'Unknown',
            style: 'Casual',
            description: 'Detected clothing item',
            confidence: 0.5,
            tags: ['needs-review'],
        },
    ];
}

const NON_RETRYABLE_TRYON_STATUSES = new Set([400, 401, 403, 422, 429]);

function extractStatusAndDetails(error: unknown): {
    status?: number;
    message?: string;
    code?: string;
} {
    const errObj = error as {
        status?: number;
        code?: string;
        message?: string;
        response?: {
            status?: number;
            data?: { error?: string; message?: string; code?: string };
        };
    } | null;
    const status = errObj?.response?.status ?? errObj?.status;
    const data = errObj?.response?.data;
    return {
        status: typeof status === 'number' ? status : undefined,
        message:
            (typeof data?.error === 'string' && data.error) ||
            (typeof data?.message === 'string' && data.message) ||
            (errObj instanceof Error ? errObj.message : undefined),
        code:
            (typeof data?.code === 'string' && data.code) ||
            (typeof errObj?.code === 'string' ? errObj.code : undefined),
    };
}

function buildStructuredHttpError(status: number, message?: string, code?: string): Error & {
    status: number;
    code?: string;
    nonRetryable: boolean;
} {
    const err = new Error(message || `Virtual try-on failed (HTTP ${status})`) as Error & {
        status: number;
        code?: string;
        nonRetryable: boolean;
    };
    err.status = status;
    if (code) err.code = code;
    err.nonRetryable = true;
    return err;
}

export async function virtualTryOn(
    humanImageBase64: string,
    garmentImageBase64: string,
    options?: {
        garmentType?: 'upper_body' | 'lower_body' | 'dresses' | 'shoes' | 'top' | 'bottom' | 'dress' | 'layer';
        description?: string;
    }
): Promise<VirtualTryOnResult> {
    const startTime = Date.now();
    const payload = {
        human_image: humanImageBase64,
        garment_image: garmentImageBase64,
        description: options?.description ?? 'clothing',
        ...(options?.garmentType ? { garment_type: options.garmentType } : {}),
    };

    const maxRetries = 3;
    let delayMs = 2000;

    for (let attempt = 0; attempt <= maxRetries; attempt++) {
        const headers = await getAuthHeaders();
        try {
            const response = await axios.post(
                `${API_URL}/try-on`,
                payload,
                {
                    headers,
                    timeout: 45000,
                }
            );

            const imageUrl = response.data?.image || response.data?.resultUrl;
            if (imageUrl) {
                return {
                    success: true,
                    imageUrl,
                    processingTime:
                        typeof response.data?.processingTimeMs === 'number'
                            ? response.data.processingTimeMs
                            : Date.now() - startTime,
                };
            }
            throw new Error('No image returned');
        } catch (error) {
            const { status, message, code } = extractStatusAndDetails(error);

            if (status && NON_RETRYABLE_TRYON_STATUSES.has(status)) {
                throw buildStructuredHttpError(status, message, code);
            }

            const supabaseUrl = Config.supabase?.url || '';
            const canUseEdgeFallback =
                Boolean(supabaseUrl) &&
                !supabaseUrl.includes('placeholder.supabase.co') &&
                (!status || status >= 500 || status === 404 || status === 410);

            if (canUseEdgeFallback) {
                try {
                    const edgeRes = await axios.post(
                        `${supabaseUrl}/functions/v1/mannequin-tryon`,
                        { action: 'legacy', ...payload },
                        { headers, timeout: 45000 }
                    );
                    const edgeImageUrl = edgeRes.data?.image || edgeRes.data?.resultUrl;
                    if (edgeImageUrl) {
                        return {
                            success: true,
                            imageUrl: edgeImageUrl,
                            processingTime:
                                typeof edgeRes.data?.processingTimeMs === 'number'
                                    ? edgeRes.data.processingTimeMs
                                    : Date.now() - startTime,
                        };
                    }
                } catch (edgeErr) {
                    const edgeInfo = extractStatusAndDetails(edgeErr);
                    if (edgeInfo.status && NON_RETRYABLE_TRYON_STATUSES.has(edgeInfo.status)) {
                        throw buildStructuredHttpError(edgeInfo.status, edgeInfo.message, edgeInfo.code);
                    }
                }
            }

            if (attempt < maxRetries) {
                await new Promise(resolve => setTimeout(resolve, delayMs));
                delayMs *= 1.5;
                continue;
            }
            handleAPIError(error, 'Virtual try-on');
        }
    }

    throw new Error('Virtual try-on failed. Please try again.');
}

export async function analyzeVideoFrames(
    frames: string[],
    options?: {
        detectOutfitChanges?: boolean;
        minAgreement?: number;
    }
): Promise<VideoAnalysisResult> {
    return withRetry(async () => {
        const response = await axios.post(
            `${ALICEVISION_URL}/analyze-video-timeline`,
            {
                frames,
                detect_outfit_changes: options?.detectOutfitChanges ?? true,
                min_agreement: options?.minAgreement ?? 0.5,
            },
            {
                headers: await getAuthHeaders(),
                timeout: VIDEO_TIMEOUT_MS,
            }
        );

        return response.data;
    });
}

export async function detectClothingEnsemble(
    imageBase64: string
): Promise<{
    success: boolean;
    items: DetectedClothingItem[];
    processingTimeMs: number;
    modelsUsed: string[];
}> {
    return withRetry(async () => {
        const response = await axios.post(
            `${ALICEVISION_URL}/detect-ensemble`,
            { image: imageBase64 },
            {
                headers: await getAuthHeaders(),
                timeout: 90000,
            }
        );

        return response.data;
    });
}

export async function segmentMultiFrame(
    frames: string[],
    minAgreement: number = 0.5
): Promise<{
    success: boolean;
    items: DetectedClothingItem[];
    framesAnalyzed: number;
    strategy: string;
}> {
    return withRetry(async () => {
        const response = await axios.post(
            `${ALICEVISION_URL}/segment-multi-frame`,
            {
                frames,
                min_agreement: minAgreement,
            },
            {
                headers: await getAuthHeaders(),
                timeout: 120000,
            }
        );

        return response.data;
    });
}
