import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { ActivityIndicator, Alert, AppState, BackHandler, Linking, Platform, StatusBar, StyleSheet, TouchableOpacity, View } from 'react-native';
import { useNavigation, useRoute, type RouteProp } from '@react-navigation/native';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import { Ionicons } from '@expo/vector-icons';
import { LinearGradient } from 'expo-linear-gradient';
import Animated, { FadeIn, FadeInUp } from 'react-native-reanimated';
import * as Haptics from 'expo-haptics';
import { useTranslation } from 'react-i18next';

import { ScaledText } from '../components/ui/ScaledText';
import { navigationRef } from '../navigation/navigationRef';
import type { RootStackParamList } from '../navigation/types';
import useSubscriptionStore, { SUBSCRIPTION_PRICING, type FeatureKey } from '../store/subscriptionStore';
import useDailyUsageStore from '../store/dailyUsageStore';
import { useStylePreferenceStore } from '../store/stylePreferenceStore';
import useWardrobeStore from '../store/wardrobeStore';
import { iapService } from '../src/services/iapService';
import { Image } from '../src/components/MediaImage';


const APPLE_EULA_URL = 'https://www.apple.com/legal/internet-services/itunes/dev/stdeula/';
const PRIVACY_POLICY_URL = 'https://aiwardrobe.app/privacy';

type SelectedPlan = 'lite' | 'premium' | 'yearly';

type PlanCard = {
    id: SelectedPlan;
    title: string;
    price: string;
    period: string;
    badge?: string;
    oldPrice?: string;
    footer: string;
    bestFor: string;
    features: string[];
    accent: [string, string];
};

const PRO_REQUIRED_FEATURES: ReadonlySet<FeatureKey> = new Set<FeatureKey>([
    'tryOns',
    'tripPlanner',
    'priorityModel',
]);

const defaultPlanForTrigger = (feature?: FeatureKey): SelectedPlan =>
    feature && PRO_REQUIRED_FEATURES.has(feature) ? 'premium' : 'lite';

const PaywallScreen = () => {
    const insets = useSafeAreaInsets();
    const navigation = useNavigation<any>();
    const route = useRoute<RouteProp<RootStackParamList, 'Paywall'>>();
    const triggerFeature = route.params?.triggerFeature;
    const triggerReason = route.params?.reason;
    const tier = useSubscriptionStore((s) => s.tier);
    const isTrialExpired = useSubscriptionStore((s) => s.isTrialExpired);
    const { completeOnboarding } = useStylePreferenceStore();
    const { t } = useTranslation();
    const [isLoading, setIsLoading] = useState<string | null>(null);
    const [verificationPending, setVerificationPending] = useState(false);
    const [selectedPlan, setSelectedPlan] = useState<SelectedPlan>(() => defaultPlanForTrigger(triggerFeature));
    const [liveLitePrice, setLiveLitePrice] = useState<string | null>(null);
    const [liveProPrice, setLiveProPrice] = useState<string | null>(null);
    const [liveYearlyPrice, setLiveYearlyPrice] = useState<string | null>(null);
    const [productsLoaded, setProductsLoaded] = useState(false);
    const [availableProductIds, setAvailableProductIds] = useState<string[]>([]);
    const [storeCheckoutPending, setStoreCheckoutPending] = useState(false);

    const wardrobeItemCount = useWardrobeStore((s) => s.items.length);

    useEffect(() => {
        if (triggerFeature) {
            setSelectedPlan(defaultPlanForTrigger(triggerFeature));
        }
    }, [triggerFeature]);

    const heroCopy = useMemo(() => {
        switch (triggerFeature) {
            case 'tryOns':
                return {
                    title: t('paywall.contextTryOnsTitle', 'Try every look on your mannequin.'),
                    subtitle: t('paywall.contextTryOnsSubtitle', 'AI Mannequin Try-On is included in Pro & Pro Yearly — see fit and drape before you wear or buy.'),
                };
            case 'aiOutfits':
                return {
                    title: t('paywall.contextAiOutfitsTitle', 'Unlock unlimited AI Outfits.'),
                    subtitle: t('paywall.contextAiOutfitsSubtitle', 'Generate weather-ready looks from your closet or shop catalog anytime with Lite or Pro.'),
                };
            case 'homeSwipes':
                return {
                    title: t('paywall.contextHomeSwipesTitle', 'You’ve used today’s 3 free swipes.'),
                    subtitle: t('paywall.contextHomeSwipesSubtitle', 'Upgrade to Lite or Pro for unlimited daily outfit swipes and personalized recommendations.'),
                };
            case 'wardrobeItems':
                return {
                    title: t('paywall.contextWardrobeItemsTitle', 'Your free closet is full.'),
                    subtitle: t('paywall.contextWardrobeItemsSubtitle', 'Free holds 20 items. Upgrade to Lite (100 items) or Pro (unlimited wardrobe).'),
                };
            case 'wardrobeScans':
                return {
                    title: t('paywall.contextWardrobeScansTitle', 'Daily scan limit reached.'),
                    subtitle: t('paywall.contextWardrobeScansSubtitle', 'Upgrade to Lite (30 scans/day) or Pro (unlimited scans) to keep digitizing your closet.'),
                };
            case 'tripPlanner':
                return {
                    title: t('paywall.contextTripPlannerTitle', 'Pack smarter with AI Trip Planner.'),
                    subtitle: t('paywall.contextTripPlannerSubtitle', 'Build multi-day travel capsules for your destination’s weather with Pro.'),
                };
            case 'fullCalendar':
                return {
                    title: t('paywall.contextFullCalendarTitle', 'Plan every day with Full Calendar.'),
                    subtitle: t('paywall.contextFullCalendarSubtitle', 'Schedule outfits ahead and track wear history with Lite or Pro.'),
                };
            case 'priorityModel':
                return {
                    title: t('paywall.contextPriorityModelTitle', 'Upgrade to our Priority AI Stylist.'),
                    subtitle: t('paywall.contextPriorityModelSubtitle', 'Faster responses, highest-accuracy styling, and ad-free experience in Pro.'),
                };
            default:
                return {
                    title: t('paywall.heroTitle'),
                    subtitle: t('paywall.heroSubtitle'),
                };
        }
    }, [triggerFeature, t]);

    const showPostTrialAiBanner =
        tier === 'free' &&
        (isTrialExpired || triggerReason === 'trial_expired' || triggerFeature === 'aiOutfits');

    const showTryOnLiteWarning = triggerFeature === 'tryOns' && selectedPlan === 'lite';

    // Exit handler — must work in every context Paywall is shown in:
    //  - Global paywall pushed over Main (canGoBack === true → goBack)
    //  - Onboarding paywall as the sole route (canGoBack === false → complete onboarding to reach Main)
    // canGoBack is read at press time (not render time) so it never goes stale.
    const closePaywall = useCallback(() => {
        void Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Light);
        try {
            if (navigation.canGoBack?.()) {
                navigation.goBack();
                return;
            }
        } catch { /* fall through to ref / onboarding fallback */ }
        try {
            if (navigationRef.isReady() && (navigationRef.canGoBack?.() ?? false)) {
                navigationRef.goBack();
                return;
            }
        } catch { /* fall through */ }
        completeOnboarding();
    }, [navigation, completeOnboarding]);

    // Android hardware back must also exit — never trap the user.
    useEffect(() => {
        const sub = BackHandler.addEventListener('hardwareBackPress', () => {
            closePaywall();
            return true;
        });
        return () => sub.remove();
    }, [closePaywall]);

    useEffect(() => {
        let cancelled = false;
        iapService.getProducts().then((products) => {
            if (cancelled) return;
            setAvailableProductIds(products.map((p) => p.id));
            setLiveLitePrice(products.find((p) => p.id === SUBSCRIPTION_PRICING.lite.productId)?.price ?? null);
            setLiveProPrice(products.find((p) => p.id === SUBSCRIPTION_PRICING.premium.productId)?.price ?? null);
            setLiveYearlyPrice(products.find((p) => p.id === SUBSCRIPTION_PRICING.vip.productId)?.price ?? null);
            setProductsLoaded(true);
        }).catch((err) => {
            console.warn('[Paywall] getProducts failed: ', err);
            if (!cancelled) {
                setAvailableProductIds([]);
                setProductsLoaded(true);
            }
        });
        return () => { cancelled = true; };
    }, []);

    const litePrice = liveLitePrice ?? '$2.99';
    const proPrice = liveProPrice ?? '$9.99';
    const yearlyPrice = liveYearlyPrice ?? '$99.99';

    const plans = useMemo<PlanCard[]>(() => [
        {
            id: 'lite',
            title: t('paywall.lite', 'Lite'),
            price: litePrice,
            period: t('paywall.perMonth', '/month'),
            footer: t('paywall.liteWeekly', '$0.69 / week'),
            bestFor: t('paywall.liteBestFor'),
            features: [t('paywall.liteFeature1'), t('paywall.liteFeature2'), t('paywall.liteFeature3'), t('paywall.liteFeature4')],
            accent: ['#73E2A7', '#64B5F6'],
        },
        {
            id: 'premium',
            title: t('paywall.pro', 'Pro'),
            price: proPrice,
            period: t('paywall.perMonth', '/month'),
            badge: t('paywall.mostPopular', 'MOST POPULAR'),
            footer: t('paywall.proWeekly', '$2.31 / week'),
            bestFor: t('paywall.proBestFor'),
            features: [t('paywall.proFeature1'), t('paywall.proFeature2'), t('paywall.proFeature3'), t('paywall.proFeature4'), t('paywall.proFeature5'), t('paywall.proFeature6'), t('paywall.proFeature7')],
            accent: ['#FFFFFF', '#A7F3FF'],
        },
        {
            id: 'yearly',
            title: t('paywall.yearlyPlan', 'Pro Yearly'),
            price: yearlyPrice,
            period: t('paywall.perYear', '/year'),
            badge: t('paywall.yearlyBadge', 'SAVE 17%'),
            oldPrice: '$119.88',
            footer: t('paywall.yearlyWeekly', '$1.92 / week'),
            bestFor: t('paywall.yearlyBestFor'),
            features: [t('paywall.yearlyFeature1'), t('paywall.yearlyFeature2'), t('paywall.yearlyFeature3'), t('paywall.yearlyFeature4')],
            accent: ['#FFD36A', '#FF7A90'],
        },
    ], [litePrice, proPrice, yearlyPrice, t]);

    const selected = plans.find((plan) => plan.id === selectedPlan) ?? plans[0];

    const getProductId = (plan: SelectedPlan): string => {
        switch (plan) {
            case 'lite': return SUBSCRIPTION_PRICING.lite.productId;
            case 'premium': return SUBSCRIPTION_PRICING.premium.productId;
            case 'yearly': return SUBSCRIPTION_PRICING.vip.productId;
        }
    };

    const resetToActivation = useCallback(() => {
        const target =
            wardrobeItemCount >= 3
                ? { name: 'AIOutfit' as const, params: { source: 'wardrobe' as const } }
                : { name: 'Camera' as const };

        setTimeout(() => {
            if (navigationRef.isReady()) {
                navigation.reset({ index: 1, routes: [{ name: 'Main' }, target] });
            } else {
                try {
                    if (navigation.canGoBack?.()) navigation.goBack();
                } catch { /* no-op */ }
            }
        }, 300);
    }, [navigation, wardrobeItemCount]);

    useEffect(() => {
        if (!verificationPending) return;
        let cancelled = false;
        let checking = false;
        const interval = setInterval(async () => {
            if (checking || AppState.currentState !== 'active') return;
            checking = true;
            try {
                const verified = await iapService.verifyServerSubscription();
                if (verified && !cancelled) {
                    setVerificationPending(false);
                    completeOnboarding();
                    await useDailyUsageStore.getState().resetToday();
                    if (!cancelled) resetToActivation();
                }
            } finally { checking = false; }
        }, 5000);
        return () => { cancelled = true; clearInterval(interval); };
    }, [verificationPending, completeOnboarding, resetToActivation]);

    const purchase = async () => {
        const productId = getProductId(selectedPlan);
        const isAvailable = !productsLoaded || availableProductIds.includes(productId);
        if (!isAvailable) {
            Alert.alert(
                t('paywall.subscriptionUnavailable'),
                t('paywall.productUnavailableBody')
            );
            return;
        }

        setIsLoading(productId);
        void Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Medium);
        try {
            const result = await iapService.purchase(productId);
            if (result.checkoutPending) {
                setStoreCheckoutPending(true);
                Alert.alert(t('paywall.purchasePending', 'Purchase still in progress'), result.error || t('paywall.purchasePendingBody'));
            } else if (result.verificationPending) {
                setStoreCheckoutPending(false);
                setVerificationPending(true);
                Alert.alert(t('paywall.verifyingPurchase'), t('paywall.verifyingPurchaseBody'));
            } else if (result.success) {
                setStoreCheckoutPending(false);
                void Haptics.notificationAsync(Haptics.NotificationFeedbackType.Success);
                completeOnboarding();
                await useDailyUsageStore.getState().resetToday();
                resetToActivation();
            } else if (result.error) {
                void Haptics.notificationAsync(Haptics.NotificationFeedbackType.Error);
                Alert.alert(t('paywall.purchaseFailed'), result.error);
            }
        } catch (error) {
            void Haptics.notificationAsync(Haptics.NotificationFeedbackType.Error);
            Alert.alert(t('paywall.purchaseFailed'), error instanceof Error ? error.message : t('paywall.somethingWrongPurchase'));
        } finally {
            setIsLoading(null);
        }
    };

    const handleRestore = async () => {
        void Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Light);
        setIsLoading('restore');
        try {
            const result = await iapService.restorePurchases();
            if (result.checkoutPending) {
                setStoreCheckoutPending(true);
                Alert.alert(t('paywall.purchasePending', 'Purchase still in progress'), result.error || t('paywall.purchasePendingBody'));
            } else if (result.verificationPending) {
                setStoreCheckoutPending(false);
                setVerificationPending(true);
                Alert.alert(t('paywall.verifyingPurchase'), t('paywall.verifyingPurchaseBody'));
            } else if (result.success) {
                setStoreCheckoutPending(false);
                completeOnboarding();
                await useDailyUsageStore.getState().resetToday();
                resetToActivation();
            } else {
                setStoreCheckoutPending(false);
                Alert.alert(t('paywall.restoreFailed'), result.error || t('paywall.noPreviousPurchases'));
            }
        } catch (error) {
            Alert.alert(t('paywall.restoreFailed'), error instanceof Error ? error.message : t('paywall.somethingWrongRestore'));
        } finally {
            setIsLoading(null);
        }
    };

    return (
        <View style={styles.screen}>
            <StatusBar barStyle="light-content" />
            {/* Compressed WebP hero (<200KB), decoded scaled with no fade to avoid jank on Paywall open. */}
            <Image
              source={require('../assets/images/basic_outfit_1.webp')}
              style={styles.backgroundImage}
              resizeMode="cover"
              resizeMethod="scale"
              fadeDuration={0}
            />
            <LinearGradient
                colors={['rgba(5,10,22,0.15)', 'rgba(5,10,22,0.72)', '#050A16', '#050A16']}
                locations={[0, 0.42, 0.68, 1]}
                style={StyleSheet.absoluteFill}
            />

            <TouchableOpacity
                style={[styles.closeButton, { top: insets.top + 10 }]}
                onPress={closePaywall}
                activeOpacity={0.75}
                hitSlop={{ top: 12, bottom: 12, left: 12, right: 12 }}
                testID="paywall-close-button"
                accessibilityLabel={t('common.close', { defaultValue: 'Close' })}
                accessibilityRole="button"
                accessibilityHint={t('paywall.closeHint', { defaultValue: 'Dismiss paywall and continue with the free version' })}
            >
                <Ionicons name="close" size={24} color="#FFFFFF" />
            </TouchableOpacity>

            <Animated.ScrollView
                contentContainerStyle={[styles.scrollContent, { paddingTop: insets.top + 196, paddingBottom: insets.bottom + 28 }]}
                showsVerticalScrollIndicator={false}
            >
                <Animated.View entering={FadeIn.duration(500)} style={styles.hero}>
                    <ScaledText style={styles.title}>{heroCopy.title}</ScaledText>
                    <ScaledText style={styles.subtitle}>
                        {heroCopy.subtitle}
                    </ScaledText>
                    {showPostTrialAiBanner ? (
                        <View style={styles.postTrialBanner} testID="paywall-post-trial-banner">
                            <View style={styles.postTrialBannerHeader}>
                                <Ionicons name="information-circle-outline" size={16} color="#A7F3FF" />
                                <ScaledText style={styles.postTrialBannerTitle}>
                                    {t('paywall.postTrialBannerTitle', 'Your 7-day free trial has ended')}
                                </ScaledText>
                            </View>
                            <ScaledText style={styles.postTrialBannerBody}>
                                {t(
                                    'paywall.postTrialBannerBody',
                                    'On the Free plan, AI Outfit creation is locked (0/day). You still keep 3 daily Home swipes, 5 wardrobe scans/day, and up to 20 closet items. Upgrade to Lite or Pro to unlock unlimited AI Outfits.'
                                )}
                            </ScaledText>
                        </View>
                    ) : null}
                </Animated.View>

                <Animated.View entering={FadeInUp.duration(160)} style={styles.planGrid}>
                    {plans.map((plan) => {
                        const isSelected = selectedPlan === plan.id;
                        const productId = getProductId(plan.id);
                        const isAvailable = !productsLoaded || availableProductIds.includes(productId);
                        return (
                            <TouchableOpacity
                                key={plan.id}
                                activeOpacity={0.9}
                                onPress={() => {
                                    setSelectedPlan(plan.id);
                                    void Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Light);
                                }}
                                style={[
                                    styles.planCard,
                                    isSelected && styles.planCardSelected,
                                    !isAvailable && styles.planCardUnavailable,
                                ]}
                            >
                                {plan.badge && (
                                    <View style={[styles.inlineBadge, isSelected && styles.inlineBadgeSelected]}>
                                        <ScaledText style={[styles.inlineBadgeText, isSelected && styles.inlineBadgeTextSelected]}>
                                            {plan.badge}
                                        </ScaledText>
                                    </View>
                                )}
                                {!isAvailable && (
                                    <View style={styles.inlineBadge}>
                                        <ScaledText style={styles.inlineBadgeText}>{t('paywall.unavailable', 'UNAVAILABLE')}</ScaledText>
                                    </View>
                                )}

                                <View>
                                    <ScaledText style={[styles.planTitle, isSelected && styles.planTitleSelected]} numberOfLines={1}>
                                        {plan.title}
                                    </ScaledText>
                                    <ScaledText style={[styles.price, isSelected && styles.priceSelected]} numberOfLines={1} adjustsFontSizeToFit>
                                        {plan.price}
                                    </ScaledText>
                                    {plan.oldPrice && (
                                        <ScaledText style={styles.oldPrice} numberOfLines={1}>
                                            {plan.oldPrice}
                                        </ScaledText>
                                    )}
                                </View>

                                <View style={styles.cardBottom}>
                                    <ScaledText style={[styles.period, isSelected && styles.periodSelected]}>{plan.period}</ScaledText>
                                    <ScaledText style={styles.cardFooter}>{plan.footer}</ScaledText>
                                </View>
                            </TouchableOpacity>
                        );
                    })}
                </Animated.View>

                <Animated.View entering={FadeInUp.duration(160)} style={styles.selectedDetails}>
                    {showTryOnLiteWarning ? (
                        <View style={styles.planMismatchNote} testID="paywall-tryon-lite-warning">
                            <Ionicons name="alert-circle-outline" size={15} color="#FFD36A" />
                            <ScaledText style={styles.planMismatchText}>
                                {t('paywall.proRequiredForTryOn', 'Pro includes unlimited AI Try-On (not included in Lite).')}
                            </ScaledText>
                        </View>
                    ) : null}
                    <ScaledText style={styles.selectedDetailTitle}>{selected.bestFor}</ScaledText>
                    <View style={styles.featureGrid}>
                        {selected.features.map((feature) => (
                            <View key={feature} style={styles.featureChip}>
                                <Ionicons name="checkmark" size={13} color="#73E2A7" />
                                <ScaledText style={styles.featureText}>{feature}</ScaledText>
                            </View>
                        ))}
                    </View>
                </Animated.View>

                <Animated.View entering={FadeInUp.duration(160)} style={styles.ctaPanel}>
                    <View>
                        <ScaledText style={styles.ctaEyebrow}>{t('paywall.selectedPlan')}</ScaledText>
                        <ScaledText style={styles.ctaPlan}>{selected.title} · {selected.price}</ScaledText>
                    </View>
                    <TouchableOpacity activeOpacity={0.88} disabled={isLoading !== null || verificationPending || storeCheckoutPending} onPress={purchase}>
                        <LinearGradient colors={['#FFFFFF', '#DCEBFF']} start={{ x: 0, y: 0 }} end={{ x: 1, y: 1 }} style={styles.continueButton}>
                            {isLoading === getProductId(selectedPlan) ? (
                                <ActivityIndicator color="#050A16" size="small" />
                            ) : (
                                <>
                                    <ScaledText style={styles.continueButtonText}>{t('paywall.continue', 'Continue')}</ScaledText>
                                    <Ionicons name="arrow-forward" size={18} color="#050A16" />
                                </>
                            )}
                        </LinearGradient>
                    </TouchableOpacity>
                </Animated.View>

                <View style={styles.footerActionsBlock}>
                    <TouchableOpacity style={styles.footerLinkTouch} onPress={handleRestore}>
                        {isLoading === 'restore' ? (
                            <ActivityIndicator color="#FFFFFF" size="small" />
                        ) : (
                            <ScaledText style={styles.footerActionLinkText}>{t('paywall.restorePurchases')}</ScaledText>
                        )}
                    </TouchableOpacity>
                    <TouchableOpacity
                        style={styles.footerLinkTouch}
                        onPress={closePaywall}
                        activeOpacity={0.7}
                        testID="paywall-continue-free-button"
                        accessibilityLabel={t('paywall.continueFree', { defaultValue: 'Continue with Free' })}
                        accessibilityRole="button"
                    >
                        <ScaledText style={styles.continueFreeText}>
                            {t('paywall.continueFree', { defaultValue: 'Continue with Free' })}
                        </ScaledText>
                    </TouchableOpacity>
                </View>

                <ScaledText style={styles.legalNotesText}>{t('paywall.termsText')}</ScaledText>

                <View style={styles.legalLinksBlock}>
                    <TouchableOpacity onPress={() => Linking.openURL(PRIVACY_POLICY_URL).catch(() => navigation.navigate('PrivacyPolicy'))}>
                        <ScaledText style={styles.legalLink}>{t('paywall.privacyPolicy')}</ScaledText>
                    </TouchableOpacity>
                    <ScaledText style={styles.legalDivider}>|</ScaledText>
                    <TouchableOpacity onPress={() => Linking.openURL(APPLE_EULA_URL).catch(() => navigation.navigate('TermsOfService'))}>
                        <ScaledText style={styles.legalLink}>{t('paywall.termsOfUse')}</ScaledText>
                    </TouchableOpacity>
                </View>
            </Animated.ScrollView>
        </View>
    );
};

const styles = StyleSheet.create({
    screen: {
        flex: 1,
        backgroundColor: '#050A16',
    },
    backgroundImage: {
        position: 'absolute',
        top: -90,
        left: 0,
        width: '100%',
        height: '58%',
    },
    closeButton: {
        position: 'absolute',
        right: 18,
        width: 44,
        height: 44,
        borderRadius: 22,
        backgroundColor: 'rgba(5,10,22,0.55)',
        alignItems: 'center',
        justifyContent: 'center',
        zIndex: 10,
        elevation: 6,
        borderWidth: 1,
        borderColor: 'rgba(255,255,255,0.32)',
    },
    scrollContent: {
        paddingHorizontal: 16,
    },
    hero: {
        marginBottom: 18,
    },
    title: {
        color: '#FFFFFF',
        fontSize: 34,
        lineHeight: 38,
        fontWeight: '900',
        letterSpacing: 0,
    },
    subtitle: {
        color: 'rgba(255,255,255,0.76)',
        fontSize: 15,
        lineHeight: 22,
        marginTop: 10,
        fontWeight: '600',
    },
    postTrialBanner: {
        marginTop: 14,
        borderRadius: 14,
        padding: 12,
        backgroundColor: 'rgba(167,243,255,0.10)',
        borderWidth: 1,
        borderColor: 'rgba(167,243,255,0.28)',
        gap: 6,
    },
    postTrialBannerHeader: {
        flexDirection: 'row',
        alignItems: 'center',
        gap: 6,
    },
    postTrialBannerTitle: {
        color: '#A7F3FF',
        fontSize: 13,
        fontWeight: '800',
        flex: 1,
    },
    postTrialBannerBody: {
        color: 'rgba(255,255,255,0.84)',
        fontSize: 12,
        lineHeight: 17,
        fontWeight: '500',
    },
    planMismatchNote: {
        flexDirection: 'row',
        alignItems: 'center',
        gap: 6,
        marginBottom: 10,
        paddingHorizontal: 10,
        paddingVertical: 8,
        borderRadius: 10,
        backgroundColor: 'rgba(255,211,106,0.14)',
        borderWidth: 1,
        borderColor: 'rgba(255,211,106,0.34)',
    },
    planMismatchText: {
        color: '#FFD36A',
        fontSize: 12,
        lineHeight: 16,
        fontWeight: '700',
        flex: 1,
    },
    planGrid: {
        flexDirection: 'row',
        gap: 8,
        marginTop: 4,
    },
    planCard: {
        flex: 1,
        minHeight: 174,
        borderRadius: 28,
        borderWidth: 1.5,
        borderColor: 'rgba(255,255,255,0.18)',
        paddingHorizontal: 10,
        paddingTop: 14,
        paddingBottom: 14,
        backgroundColor: 'rgba(255,255,255,0.08)',
        justifyContent: 'space-between',
        position: 'relative',
        ...Platform.select({
            ios: {
                shadowColor: '#000000',
                shadowOffset: { width: 0, height: 10 },
                shadowOpacity: 0.18,
                shadowRadius: 18,
            },
            android: { elevation: 5 },
        }),
    },
    planCardSelected: {
        borderColor: 'rgba(255,255,255,0.72)',
        borderWidth: 2,
        backgroundColor: 'rgba(255,255,255,0.15)',
    },
    planCardUnavailable: {
        opacity: 0.48,
    },
    planTitle: {
        color: 'rgba(255,255,255,0.72)',
        fontSize: 16,
        fontWeight: '800',
        letterSpacing: 0,
    },
    price: {
        color: '#FFFFFF',
        fontSize: 24,
        fontWeight: '900',
        letterSpacing: 0,
        marginTop: 10,
    },
    planTitleSelected: {
        color: '#FFFFFF',
    },
    priceSelected: {
        color: '#FFFFFF',
    },
    oldPrice: {
        color: 'rgba(255,255,255,0.50)',
        fontSize: 13,
        fontWeight: '700',
        textDecorationLine: 'line-through',
        marginTop: 8,
    },
    inlineBadge: {
        alignSelf: 'flex-start',
        borderRadius: 8,
        paddingHorizontal: 7,
        paddingVertical: 5,
        backgroundColor: 'rgba(255,255,255,0.12)',
        borderWidth: 1,
        borderColor: 'rgba(255,255,255,0.18)',
        marginBottom: 8,
    },
    inlineBadgeSelected: {
        backgroundColor: 'rgba(255,255,255,0.22)',
        borderColor: 'rgba(255,255,255,0.34)',
    },
    inlineBadgeText: {
        color: 'rgba(255,255,255,0.72)',
        fontSize: 9,
        fontWeight: '900',
        textAlign: 'center',
    },
    inlineBadgeTextSelected: {
        color: '#FFFFFF',
    },
    cardBottom: {
        gap: 4,
    },
    period: {
        color: 'rgba(255,255,255,0.62)',
        fontSize: 11,
        fontWeight: '800',
    },
    periodSelected: {
        color: 'rgba(255,255,255,0.80)',
    },
    cardFooter: {
        color: 'rgba(255,255,255,0.50)',
        fontSize: 11,
        fontWeight: '700',
    },
    selectedDetails: {
        marginTop: 12,
        borderRadius: 14,
        padding: 14,
        backgroundColor: 'rgba(255,255,255,0.08)',
        borderWidth: 1,
        borderColor: 'rgba(255,255,255,0.12)',
    },
    selectedDetailTitle: {
        color: 'rgba(255,255,255,0.82)',
        fontSize: 13,
        lineHeight: 18,
        fontWeight: '700',
    },
    featureGrid: {
        flexDirection: 'row',
        flexWrap: 'wrap',
        gap: 7,
        marginTop: 14,
    },
    featureChip: {
        flexDirection: 'row',
        alignItems: 'center',
        gap: 5,
        maxWidth: '100%',
        borderRadius: 8,
        paddingHorizontal: 8,
        paddingVertical: 6,
        backgroundColor: 'rgba(255,255,255,0.10)',
    },
    featureText: {
        color: 'rgba(255,255,255,0.90)',
        fontSize: 11,
        fontWeight: '700',
    },
    ctaPanel: {
        marginTop: 16,
        borderRadius: 12,
        padding: 14,
        backgroundColor: 'rgba(255,255,255,0.10)',
        borderWidth: 1,
        borderColor: 'rgba(255,255,255,0.14)',
        gap: 12,
    },
    ctaEyebrow: {
        color: 'rgba(255,255,255,0.58)',
        fontSize: 11,
        fontWeight: '800',
        textTransform: 'uppercase',
    },
    ctaPlan: {
        color: '#FFFFFF',
        fontSize: 18,
        fontWeight: '900',
        marginTop: 2,
    },
    continueButton: {
        height: 54,
        borderRadius: 10,
        alignItems: 'center',
        justifyContent: 'center',
        flexDirection: 'row',
        gap: 8,
    },
    continueButtonText: {
        color: '#050A16',
        fontSize: 16,
        fontWeight: '900',
    },
    footerActionsBlock: {
        alignItems: 'center',
        paddingVertical: 14,
    },
    footerLinkTouch: {
        paddingVertical: 6,
        paddingHorizontal: 10,
    },
    footerActionLinkText: {
        fontSize: 13,
        color: '#FFFFFF',
        fontWeight: '800',
    },
    continueFreeText: {
        fontSize: 13,
        color: 'rgba(255,255,255,0.72)',
        fontWeight: '700',
        textDecorationLine: 'underline',
    },
    legalNotesText: {
        fontSize: 10,
        color: 'rgba(255,255,255,0.48)',
        textAlign: 'center',
        lineHeight: 15,
        paddingHorizontal: 8,
    },
    legalLinksBlock: {
        flexDirection: 'row',
        justifyContent: 'center',
        alignItems: 'center',
        gap: 12,
        marginTop: 14,
    },
    legalLink: {
        fontSize: 12,
        color: '#FFFFFF',
        fontWeight: '700',
        textDecorationLine: 'underline',
    },
    legalDivider: {
        fontSize: 12,
        color: 'rgba(255,255,255,0.20)',
    },
});

export default PaywallScreen;
