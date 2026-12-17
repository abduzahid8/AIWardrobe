const mockUpdateUser = jest.fn();
const mockFrom = jest.fn();

jest.mock('../../lib/supabase', () => ({
    supabase: {
        auth: {
            updateUser: (...args: any[]) => mockUpdateUser(...args),
        },
        from: (table: string) => mockFrom(table),
    },
}));

import { authEvents } from '../../store/authEvents';
import { useStylePreferenceStore } from '../../store/stylePreferenceStore';

function mockTable(handlers: Record<string, { data?: any; count?: number | null; error?: any }>) {
    mockFrom.mockImplementation((table: string) => {
        const res = handlers[table] ?? { data: null, count: 0, error: null };
        const builder: any = {
            select: () => builder,
            eq: () => builder,
            maybeSingle: () => Promise.resolve({ data: res.data ?? null, error: res.error ?? null }),
            upsert: () => Promise.resolve({ data: null, error: res.error ?? null }),
            then: (onFulfilled: any, onRejected: any) =>
                Promise.resolve({ data: res.data ?? null, count: res.count ?? 0, error: res.error ?? null }).then(onFulfilled, onRejected),
        };
        return builder;
    });
}

describe('stylePreferenceStore cloud onboarding sync', () => {
    beforeEach(() => {
        jest.clearAllMocks();
        authEvents.emitLogout();
        useStylePreferenceStore.getState().clearAll();
        mockUpdateUser.mockResolvedValue({ data: {}, error: null });
        mockTable({});
    });

    it('syncs onboarding_completed and user_style_dna when completeOnboarding is called', async () => {
        authEvents.emitLogin('user-1');
        useStylePreferenceStore.getState().setPreferences({
            stylePersonality: 'minimalist',
            favoriteColors: ['navy'],
        });

        useStylePreferenceStore.getState().completeOnboarding();
        await Promise.resolve();
        await Promise.resolve();

        expect(useStylePreferenceStore.getState().hasCompletedOnboarding).toBe(true);
        expect(useStylePreferenceStore.getState().onboardingResolved).toBe(true);
        expect(mockUpdateUser).toHaveBeenCalledWith({ data: { onboarding_completed: true } });
        expect(mockFrom).toHaveBeenCalledWith('user_style_dna');
    });

    it('immediately skips quiz when session user_metadata has onboarding_completed', async () => {
        authEvents.emitLogin('user-meta');
        useStylePreferenceStore.setState({ hasCompletedOnboarding: false, onboardingResolved: false });
        mockTable({
            user_style_dna: {
                data: { style_preferences: { stylePersonality: 'old_money', favoriteColors: ['cream'] } },
            },
        });

        const completed = await useStylePreferenceStore.getState().hydrateOnboardingFromCloud({
            user: { id: 'user-meta', user_metadata: { onboarding_completed: true } },
        });

        expect(completed).toBe(true);
        expect(useStylePreferenceStore.getState().hasCompletedOnboarding).toBe(true);
        expect(useStylePreferenceStore.getState().onboardingResolved).toBe(true);
    });

    it('skips quiz for returning user with existing wardrobe/outfits or older account', async () => {
        authEvents.emitLogin('user-returning');
        useStylePreferenceStore.setState({ hasCompletedOnboarding: false, onboardingResolved: false });
        mockTable({
            user_style_dna: { data: null },
            clothing_items: { count: 4 },
            saved_outfits: { count: 0 },
            body_profiles: { count: 0 },
        });

        const completed = await useStylePreferenceStore.getState().hydrateOnboardingFromCloud({
            user: { id: 'user-returning', user_metadata: {} },
        });

        expect(completed).toBe(true);
        expect(useStylePreferenceStore.getState().hasCompletedOnboarding).toBe(true);
        expect(useStylePreferenceStore.getState().onboardingResolved).toBe(true);
        expect(mockUpdateUser).toHaveBeenCalledWith({ data: { onboarding_completed: true } });
    });

    it('keeps brand-new users on quiz and marks onboardingResolved=true', async () => {
        authEvents.emitLogin('user-new');
        useStylePreferenceStore.setState({ hasCompletedOnboarding: false, onboardingResolved: false });
        const nowIso = '2026-12-17T12:00:00.000Z';

        const completed = await useStylePreferenceStore.getState().hydrateOnboardingFromCloud({
            user: {
                id: 'user-new',
                user_metadata: {},
                created_at: nowIso,
                last_sign_in_at: nowIso,
            },
        });

        expect(completed).toBe(false);
        expect(useStylePreferenceStore.getState().hasCompletedOnboarding).toBe(false);
        expect(useStylePreferenceStore.getState().onboardingResolved).toBe(true);
        expect(mockUpdateUser).not.toHaveBeenCalled();
    });
});
