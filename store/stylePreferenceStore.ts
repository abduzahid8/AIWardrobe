import { create } from 'zustand';
import { persist, createJSONStorage } from 'zustand/middleware';
import AsyncStorage from '@react-native-async-storage/async-storage';
import { authEvents } from './authEvents';

/**
 * Style Preference Store
 * Stores user's style preferences learned from onboarding quiz and ongoing interactions
 */

export interface StylePreference {
    // Basic info
    bodyType?: 'petite' | 'tall' | 'curvy' | 'athletic' | 'average';
    stylePersonality?: 'classic' | 'semi-classic' | 'semi_classic' | 'minimalist' | 'casual' | 'old_money';

    // Colors
    favoriteColors: string[];
    avoidColors: string[];

    // Patterns
    likedPatterns: string[];  // 'solid', 'stripes', 'floral', 'plaid', 'geometric', 'animal'
    dislikedPatterns: string[];

    // Fit preferences
    fitPreference: 'loose' | 'fitted' | 'balanced';

    // Occasions & Lifestyle
    primaryOccasions: string[];  // 'work', 'casual', 'date', 'fitness', 'formal', 'travel'
    workDressCode?: 'formal' | 'business_casual' | 'casual' | 'creative' | 'none';

    // Brands (optional)
    favoriteBrands: string[];
    avoidBrands: string[];

    // Budget
    priceRange: {
        min: number;
        max: number;
        currency: string;
    };

    // Sustainability
    prefersSustainable: boolean;

    // Goals
    styleGoals: string[];  // 'organize_closet', 'get_styled', 'shop_smarter', 'build_capsule', 'explore_trends'
}

export interface OutfitFeedback {
    outfitId: string;
    liked: boolean;
    superLiked?: boolean;
    skipped?: boolean;
    timestamp: Date;
    occasion?: string;
    items?: string[];  // Item IDs in the outfit
}

interface StylePreferenceState {
    // Preferences
    preferences: StylePreference;

    // Outfit feedback history
    outfitFeedback: OutfitFeedback[];

    // Onboarding status
    hasCompletedOnboarding: boolean;
    onboardingStep: number;
    onboardingResolved: boolean;

    // Derived stats
    totalLikes: number;
    totalDislikes: number;

    // Actions
    setPreferences: (prefs: Partial<StylePreference>) => void;
    addOutfitFeedback: (feedback: OutfitFeedback) => void;
    likeOutfit: (outfitId: string, items?: string[], occasion?: string) => void;
    dislikeOutfit: (outfitId: string, items?: string[], occasion?: string) => void;
    superLikeOutfit: (outfitId: string, items?: string[], occasion?: string) => void;
    skipOutfit: (outfitId: string) => void;

    // Onboarding
    completeOnboarding: () => void;
    setOnboardingStep: (step: number) => void;
    resetOnboarding: () => void;
    persistOnboardingToCloud: (prefs?: Partial<StylePreference>) => Promise<void>;
    hydrateOnboardingFromCloud: (session: {
        user: {
            id: string;
            user_metadata?: Record<string, unknown>;
            created_at?: string;
            last_sign_in_at?: string;
        };
    }) => Promise<boolean>;

    // Helpers
    getPreferenceScore: (outfit: any) => number;
    getLearnedColorPreferences: () => { liked: string[]; disliked: string[] };
    clearAll: () => void;
}

const DEFAULT_PREFERENCES: StylePreference = {
    favoriteColors: [],
    avoidColors: [],
    likedPatterns: [],
    dislikedPatterns: [],
    fitPreference: 'balanced',
    primaryOccasions: [],
    favoriteBrands: [],
    avoidBrands: [],
    priceRange: { min: 0, max: 500, currency: 'USD' },
    prefersSustainable: false,
    styleGoals: [],
};

export const useStylePreferenceStore = create<StylePreferenceState>()(
    persist(
        (set, get) => ({
            preferences: DEFAULT_PREFERENCES,
            outfitFeedback: [],
            hasCompletedOnboarding: false,
            onboardingStep: 0,
            onboardingResolved: true,
            totalLikes: 0,
            totalDislikes: 0,

            setPreferences: (prefs) => set((state) => ({
                preferences: { ...state.preferences, ...prefs }
            })),

            addOutfitFeedback: (feedback) => set((state) => {
                const newFeedback = [...state.outfitFeedback, feedback];
                // Keep last 500 feedback items
                const trimmedFeedback = newFeedback.slice(-500);

                const totalLikes = trimmedFeedback.filter(f => f.liked || f.superLiked).length;
                const totalDislikes = trimmedFeedback.filter(f => !f.liked && !f.skipped).length;

                return {
                    outfitFeedback: trimmedFeedback,
                    totalLikes,
                    totalDislikes
                };
            }),

            likeOutfit: (outfitId, items, occasion) => {
                get().addOutfitFeedback({
                    outfitId,
                    liked: true,
                    timestamp: new Date(),
                    items,
                    occasion
                });
            },

            dislikeOutfit: (outfitId, items, occasion) => {
                get().addOutfitFeedback({
                    outfitId,
                    liked: false,
                    timestamp: new Date(),
                    items,
                    occasion
                });
            },

            superLikeOutfit: (outfitId, items, occasion) => {
                get().addOutfitFeedback({
                    outfitId,
                    liked: true,
                    superLiked: true,
                    timestamp: new Date(),
                    items,
                    occasion
                });
            },

            skipOutfit: (outfitId) => {
                get().addOutfitFeedback({
                    outfitId,
                    liked: false,
                    skipped: true,
                    timestamp: new Date()
                });
            },

            completeOnboarding: () => {
                set({
                    hasCompletedOnboarding: true,
                    onboardingStep: -1, // Completed
                    onboardingResolved: true,
                });
                void get().persistOnboardingToCloud();
            },

            setOnboardingStep: (step) => set({ onboardingStep: step }),

            resetOnboarding: () => set({
                hasCompletedOnboarding: false,
                onboardingStep: 0,
                onboardingResolved: true,
                preferences: DEFAULT_PREFERENCES
            }),

            persistOnboardingToCloud: async (prefs) => {
                const userId = authEvents.getUserId();
                if (!userId) return;
                const mergedPrefs = {
                    ...get().preferences,
                    ...(prefs ?? {}),
                    onboardingCompleted: true,
                };
                try {
                    // Lazy-require avoids import cycles with supabase / auth.
                    // eslint-disable-next-line @typescript-eslint/no-var-requires
                    const { supabase } = require('../lib/supabase') as typeof import('../lib/supabase');
                    await Promise.allSettled([
                        supabase.auth.updateUser({ data: { onboarding_completed: true } }),
                        supabase.from('user_style_dna').upsert(
                            { user_id: userId, style_preferences: mergedPrefs },
                            { onConflict: 'user_id' }
                        ),
                    ]);
                } catch {
                    // Best-effort cloud sync; local completion remains authoritative.
                }
            },

            hydrateOnboardingFromCloud: async (session) => {
                const userId = session.user.id;
                const revision = authEvents.getRevision();
                const stillCurrent = () =>
                    authEvents.getRevision() === revision && authEvents.getUserId() === userId;

                const applyCloudPrefs = (raw: unknown) => {
                    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return;
                    const record = raw as Record<string, unknown>;
                    const patch: Partial<StylePreference> = {};
                    if (typeof record.stylePersonality === 'string') {
                        patch.stylePersonality = record.stylePersonality as StylePreference['stylePersonality'];
                    }
                    if (Array.isArray(record.favoriteColors)) {
                        patch.favoriteColors = record.favoriteColors.filter((c): c is string => typeof c === 'string');
                    }
                    if (Array.isArray(record.avoidColors)) {
                        patch.avoidColors = record.avoidColors.filter((c): c is string => typeof c === 'string');
                    }
                    if (Array.isArray(record.primaryOccasions)) {
                        patch.primaryOccasions = record.primaryOccasions.filter((o): o is string => typeof o === 'string');
                    }
                    if (record.fitPreference === 'loose' || record.fitPreference === 'fitted' || record.fitPreference === 'balanced') {
                        patch.fitPreference = record.fitPreference;
                    }
                    if (typeof record.prefersSustainable === 'boolean') {
                        patch.prefersSustainable = record.prefersSustainable;
                    }
                    if (Array.isArray(record.styleGoals)) {
                        patch.styleGoals = record.styleGoals.filter((g): g is string => typeof g === 'string');
                    }
                    if (Object.keys(patch).length > 0) {
                        set((state) => ({ preferences: { ...state.preferences, ...patch } }));
                    }
                };

                try {
                    // eslint-disable-next-line @typescript-eslint/no-var-requires
                    const { supabase } = require('../lib/supabase') as typeof import('../lib/supabase');

                    if (session.user.user_metadata?.onboarding_completed === true) {
                        set({
                            hasCompletedOnboarding: true,
                            onboardingStep: -1,
                            onboardingResolved: true,
                        });
                        void Promise.resolve(
                            supabase
                                .from('user_style_dna')
                                .select('style_preferences')
                                .eq('user_id', userId)
                                .maybeSingle()
                        )
                            .then(({ data }) => {
                                if (stillCurrent() && data?.style_preferences) {
                                    applyCloudPrefs(data.style_preferences);
                                }
                            })
                            .catch(() => undefined);
                        return true;
                    }

                    const timeout = new Promise<null>((resolve) => setTimeout(() => resolve(null), 2500));
                    const check = Promise.allSettled([
                        supabase
                            .from('user_style_dna')
                            .select('style_preferences')
                            .eq('user_id', userId)
                            .maybeSingle(),
                        supabase
                            .from('clothing_items')
                            .select('id', { count: 'exact', head: true })
                            .eq('user_id', userId),
                        supabase
                            .from('saved_outfits')
                            .select('id', { count: 'exact', head: true })
                            .eq('user_id', userId),
                        supabase
                            .from('body_profiles')
                            .select('id', { count: 'exact', head: true })
                            .eq('user_id', userId),
                    ]);

                    const settled = await Promise.race([check, timeout]);
                    if (!stillCurrent()) return false;

                    const dnaPrefs =
                        settled && settled[0].status === 'fulfilled'
                            ? (settled[0].value.data?.style_preferences as Record<string, unknown> | undefined)
                            : undefined;
                    const hasDnaPrefs = Boolean(
                        dnaPrefs &&
                            (dnaPrefs.onboardingCompleted === true ||
                                typeof dnaPrefs.stylePersonality === 'string' ||
                                (Array.isArray(dnaPrefs.favoriteColors) && dnaPrefs.favoriteColors.length > 0) ||
                                (Array.isArray(dnaPrefs.primaryOccasions) && dnaPrefs.primaryOccasions.length > 0) ||
                                (Array.isArray(dnaPrefs.styleGoals) && dnaPrefs.styleGoals.length > 0))
                    );
                    const hasExistingActivity = Boolean(
                        settled &&
                            [settled[1], settled[2], settled[3]].some(
                                (r) => r.status === 'fulfilled' && (r.value.count ?? 0) > 0
                            )
                    );
                    const createdMs = session.user.created_at ? Date.parse(session.user.created_at) : NaN;
                    const lastSignInMs = session.user.last_sign_in_at ? Date.parse(session.user.last_sign_in_at) : NaN;
                    const isReturningAccount =
                        Number.isFinite(createdMs) &&
                        Number.isFinite(lastSignInMs) &&
                        lastSignInMs - createdMs > 60_000;

                    if (hasDnaPrefs || hasExistingActivity || isReturningAccount) {
                        if (dnaPrefs) applyCloudPrefs(dnaPrefs);
                        set({
                            hasCompletedOnboarding: true,
                            onboardingStep: -1,
                            onboardingResolved: true,
                        });
                        void supabase.auth
                            .updateUser({ data: { onboarding_completed: true } })
                            .catch(() => undefined);
                        return true;
                    }

                    set({ onboardingResolved: true });
                    return false;
                } catch {
                    if (stillCurrent()) {
                        set({ onboardingResolved: true });
                    }
                    return false;
                }
            },

            getPreferenceScore: (outfit) => {
                const { preferences, outfitFeedback } = get();
                let score = 50; // Base score

                // Check color match
                if (outfit.colors) {
                    outfit.colors.forEach((color: string) => {
                        if (preferences.favoriteColors.includes(color.toLowerCase())) {
                            score += 10;
                        }
                        if (preferences.avoidColors.includes(color.toLowerCase())) {
                            score -= 15;
                        }
                    });
                }

                // Check occasion match
                if (outfit.occasion && preferences.primaryOccasions.includes(outfit.occasion)) {
                    score += 15;
                }

                // Check pattern match
                if (outfit.pattern) {
                    if (preferences.likedPatterns.includes(outfit.pattern)) {
                        score += 10;
                    }
                    if (preferences.dislikedPatterns.includes(outfit.pattern)) {
                        score -= 10;
                    }
                }

                // Learn from similar past feedback
                const similarFeedback = outfitFeedback.filter(f =>
                    f.occasion === outfit.occasion ||
                    f.items?.some(item => outfit.items?.includes(item))
                );

                similarFeedback.forEach(f => {
                    if (f.liked) score += 5;
                    if (f.superLiked) score += 10;
                    if (!f.liked && !f.skipped) score -= 5;
                });

                return Math.max(0, Math.min(100, score));
            },

            getLearnedColorPreferences: () => {
                const { outfitFeedback, preferences } = get();

                // Start with explicitly set preferences as the base
                const colorCounts: Record<string, { liked: number; disliked: number }> = {};

                // Seed from explicit preferences (high weight)
                preferences.favoriteColors.forEach(color => {
                    const key = color.toLowerCase();
                    colorCounts[key] = colorCounts[key] || { liked: 0, disliked: 0 };
                    colorCounts[key].liked += 3;
                });
                preferences.avoidColors.forEach(color => {
                    const key = color.toLowerCase();
                    colorCounts[key] = colorCounts[key] || { liked: 0, disliked: 0 };
                    colorCounts[key].disliked += 3;
                });

                // Learn from outfit feedback — items carry color tags
                outfitFeedback.forEach(feedback => {
                    if (!feedback.items) return;
                    feedback.items.forEach(itemId => {
                        // itemId may encode color info as "color:blue" or similar
                        const colorMatch = itemId.match(/color:([a-z]+)/i);
                        if (!colorMatch) return;
                        const color = colorMatch[1].toLowerCase();
                        colorCounts[color] = colorCounts[color] || { liked: 0, disliked: 0 };
                        if (feedback.liked || feedback.superLiked) {
                            colorCounts[color].liked += feedback.superLiked ? 2 : 1;
                        } else if (!feedback.skipped) {
                            colorCounts[color].disliked += 1;
                        }
                    });
                });

                const liked: string[] = [];
                const disliked: string[] = [];

                Object.entries(colorCounts).forEach(([color, counts]) => {
                    const total = counts.liked + counts.disliked;
                    if (total === 0) return;
                    const likeRatio = counts.liked / total;
                    if (likeRatio >= 0.65) {
                        liked.push(color);
                    } else if (likeRatio <= 0.35) {
                        disliked.push(color);
                    }
                });

                return { liked, disliked };
            },

            clearAll: () => set({
                preferences: DEFAULT_PREFERENCES,
                outfitFeedback: [],
                hasCompletedOnboarding: false,
                onboardingStep: 0,
                onboardingResolved: false,
                totalLikes: 0,
                totalDislikes: 0
            })
        }),
        {
            name: 'style-preferences',
            storage: createJSONStorage(() => AsyncStorage),
            partialize: (state) => ({
                preferences: state.preferences,
                outfitFeedback: state.outfitFeedback,
                hasCompletedOnboarding: state.hasCompletedOnboarding,
                onboardingStep: state.onboardingStep,
                totalLikes: state.totalLikes,
                totalDislikes: state.totalDislikes,
            }),
        }
    )
);

export default useStylePreferenceStore;
