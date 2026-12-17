import { createClient } from "@supabase/supabase-js";
import "dotenv/config";
import logger from "../utils/logger.js";

/**
 * Subscription Guard Middleware
 *
 * Server-side enforcement of subscription tiers on premium features.
 * Queries Supabase `subscriptions` table AND `profiles.trial_started_at`
 * (matching 027_authoritative_usage.sql effective_subscription_tier).
 *
 * Usage:
 *   router.post('/premium-feature', authenticateToken, requireTier('premium'), handler);
 *   router.post('/vip-feature', authenticateToken, requireTier('vip'), handler);
 */

const SUPABASE_URL = process.env.SUPABASE_URL;
const SUPABASE_SERVICE_ROLE_KEY = process.env.SUPABASE_SERVICE_ROLE_KEY;

const FREE_TRIAL_MS = 7 * 24 * 60 * 60 * 1000;

let supabaseAdmin = null;
if (SUPABASE_URL && SUPABASE_SERVICE_ROLE_KEY) {
    supabaseAdmin = createClient(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY, {
        auth: { autoRefreshToken: false, persistSession: false },
    });
}

// In-memory tier cache to reduce DB lookups (5-minute TTL)
const tierCache = new Map();
const CACHE_TTL_MS = 5 * 60 * 1000;

/**
 * Tier hierarchy: free < lite < premium < vip
 * (lite sits between free and premium — blocked from premium endpoints)
 */
const TIER_LEVEL = { free: 0, lite: 1, premium: 2, vip: 3 };

function isDevAuthBypassActive() {
    return (
        String(process.env.DEV_AUTH_BYPASS || "").toLowerCase() === "true" &&
        String(process.env.NODE_ENV || "").toLowerCase() === "development"
    );
}

/**
 * Look up user's active subscription tier (including active 7-day trial on profiles).
 * Returns 'free' if no active subscription or active trial exists.
 */
export async function getUserTier(userId, clientOverride = null) {
    if (isDevAuthBypassActive()) {
        return "premium";
    }

    // Check cache first (skip cache when an explicit clientOverride is injected in tests)
    if (!clientOverride) {
        const cached = tierCache.get(userId);
        if (cached && Date.now() - cached.timestamp < CACHE_TTL_MS) {
            return cached.tier;
        }
    }

    const client = clientOverride || supabaseAdmin;
    if (!client) {
        return "free";
    }

    try {
        const now = Date.now();
        const nowIso = new Date(now).toISOString();

        const { data: subRows, error: subErr } = await client
            .from("subscriptions")
            .select("tier, status, end_date, trial_end_date")
            .eq("user_id", userId)
            .in("status", ["active", "trial", "cancelled"]);

        if (subErr) {
            logger.error("Subscription lookup error:", subErr);
            return "free";
        }

        const qualifying = (Array.isArray(subRows) ? subRows : subRows ? [subRows] : []).filter((row) => {
            if (!row || !["lite", "premium", "vip"].includes(row.tier)) return false;
            if (row.status === "cancelled" && (!row.end_date || Date.parse(row.end_date) <= now)) {
                return false;
            }
            if (row.end_date && Date.parse(row.end_date) <= now) {
                return false;
            }
            if (row.status === "trial" && row.trial_end_date && Date.parse(row.trial_end_date) <= now) {
                return false;
            }
            return true;
        });

        let resolvedTier = null;
        if (qualifying.length > 0) {
            qualifying.sort((a, b) => (TIER_LEVEL[b.tier] || 0) - (TIER_LEVEL[a.tier] || 0));
            resolvedTier = qualifying[0].tier;
        } else {
            // Fall back to 7-day trial on profiles.trial_started_at (matches 027_authoritative_usage.sql)
            const { data: profile, error: profErr } = await client
                .from("profiles")
                .select("trial_started_at")
                .eq("id", userId)
                .maybeSingle();

            if (profErr) {
                logger.error("Trial profile lookup error:", profErr);
                return "free";
            }

            if (profile?.trial_started_at) {
                const startedMs = Date.parse(profile.trial_started_at);
                if (Number.isFinite(startedMs) && startedMs <= now && now - startedMs < FREE_TRIAL_MS) {
                    resolvedTier = "premium";
                }
            }
        }

        const tier = resolvedTier || "free";

        if (!clientOverride) {
            tierCache.set(userId, { tier, timestamp: now });
        }

        return tier;
    } catch (error) {
        logger.error("Subscription guard error:", error);
        return "free";
    }
}

/**
 * Middleware factory: requires a minimum subscription tier.
 *
 * @param {string} minTier — 'premium' or 'vip'
 * @param {object} [opts] — optional test overrides ({ getUserTier, supabaseClient })
 * @returns Express middleware
 */
export const requireTier = (minTier, opts = {}) => {
    const tierLookup = opts.getUserTier || ((uid) => getUserTier(uid, opts.supabaseClient || null));
    return async (req, res, next) => {
        if (!req.user?.id) {
            return res.status(401).json({
                error: "Authentication required",
                code: "AUTH_REQUIRED",
            });
        }

        const userTier = await tierLookup(req.user.id);
        const userLevel = TIER_LEVEL[userTier] || 0;
        const requiredLevel = TIER_LEVEL[minTier] || 0;

        if (userLevel < requiredLevel) {
            return res.status(403).json({
                error: `This feature requires a ${minTier} subscription.`,
                code: "UPGRADE_REQUIRED",
                currentTier: userTier,
                requiredTier: minTier,
                upgradeUrl: "/paywall",
            });
        }

        req.subscriptionTier = userTier;
        next();
    };
};

/**
 * Middleware: attach subscription tier to request without blocking.
 */
export const attachTier = async (req, res, next) => {
    if (req.user?.id) {
        req.subscriptionTier = await getUserTier(req.user.id);
    } else {
        req.subscriptionTier = "free";
    }
    next();
};

/**
 * Clear the tier cache for a specific user (call after subscription changes).
 */
export const clearTierCache = (userId) => {
    if (userId) tierCache.delete(userId);
    else tierCache.clear();
};

export default { requireTier, attachTier, clearTierCache, getUserTier };
