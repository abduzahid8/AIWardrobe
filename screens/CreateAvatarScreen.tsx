import React, { useState, useMemo, useCallback } from "react";
import { View, StyleSheet, TouchableOpacity, Dimensions, Platform, ScrollView, TextInput, KeyboardAvoidingView, Keyboard, ActivityIndicator, Alert } from 'react-native';
import { ScaledText } from '../components/ui/ScaledText';
import { SafeAreaView } from "react-native-safe-area-context";
import { Ionicons } from "@expo/vector-icons";
import { useAppNavigation } from '../hooks/useAppNavigation';
import * as Haptics from "expo-haptics";
import * as ImagePicker from "expo-image-picker";
import { BlurView } from "expo-blur";
import { LinearGradient } from "expo-linear-gradient";

import AppColors from "../constants/AppColors";
import LiquidGlass2026Theme from "../constants/LiquidGlass2026Theme";
import { useTranslation } from 'react-i18next';

const { width } = Dimensions.get("window");

import { BODY_TYPES, BodyTypeId } from "../src/types/bodyTypes";
import useAvatarStore from "../store/avatarStore";
import useAuthStore from "../store/auth";
import useBodyProfileStore, { selectActiveMannequinSpec, selectActiveProfile } from "../store/bodyProfileStore";
import MannequinCanvas from "../src/components/MannequinCanvas";
import { buildOfflineFallbackMannequinSpec, deriveMannequinFromPhoto } from "../src/services/mannequinService";
import type { MannequinSpec } from "../src/types/mannequin";

export default function CreateAvatarScreen() {
    const { t } = useTranslation();
    const navigation = useAppNavigation();
    
    // Selective subscriptions — whole-store sub re-rendered on every keystroke save.
    const storedHeight = useAvatarStore((s) => s.heightCm);
    const storedWeight = useAvatarStore((s) => s.weightKg);
    const storedBodyType = useAvatarStore((s) => s.bodyType);
    const storedGender = useAvatarStore((s) => s.gender);
    const setMeasurements = useAvatarStore((s) => s.setMeasurements);
    const setStoreGender = useAvatarStore((s) => s.setGender);

    const user = useAuthStore((s) => s.user);
    const activeProfile = useBodyProfileStore(selectActiveProfile);
    const activeMannequinSpec = useBodyProfileStore(selectActiveMannequinSpec);
    const createProfile = useBodyProfileStore((s) => s.createProfile);
    const setMannequinSpec = useBodyProfileStore((s) => s.setMannequinSpec);
    const setBpHeight = useBodyProfileStore((s) => s.setHeight);
    const setBpWeight = useBodyProfileStore((s) => s.setWeight);
    const setBpBodyType = useBodyProfileStore((s) => s.setBodyType);
    const setBpGender = useBodyProfileStore((s) => s.setGender);

    // Local State for real measurements
    const [heightCm, setHeightCm] = useState(
        activeProfile?.height?.valueCm ? String(Math.round(activeProfile.height.valueCm)) : (storedHeight || "175")
    );
    const [weightKg, setWeightKg] = useState(
        activeProfile?.weightKg ? String(Math.round(activeProfile.weightKg)) : (storedWeight || "70")
    );
    const [bodyType, setBodyType] = useState<BodyTypeId>((activeProfile?.bodyType as BodyTypeId) || storedBodyType || "average");
    const [gender, setGender] = useState<"male" | "female">(
        activeProfile?.gender === 'female' ? 'female' : (storedGender || "male")
    );
    const [derivedSpec, setDerivedSpec] = useState<MannequinSpec | null>(activeMannequinSpec ?? null);
    const [derivingPhoto, setDerivingPhoto] = useState(false);

    const previewSpec = useMemo<MannequinSpec>(() => {
        if (derivedSpec) return derivedSpec;
        return buildOfflineFallbackMannequinSpec({
            heightCm: parseInt(heightCm, 10) || 175,
            weightKg: parseInt(weightKg, 10) || 70,
            bodyType,
            gender,
        });
    }, [derivedSpec, heightCm, weightKg, bodyType, gender]);

    const handleUploadPhotoToDerive = useCallback(async () => {
        try {
            const perm = await ImagePicker.requestMediaLibraryPermissionsAsync();
            if (perm.status !== 'granted') {
                Alert.alert(
                    t('profile.permissionNeeded', { defaultValue: 'Permission Needed' }),
                    t('profile.allowPhotoLibrary', { defaultValue: 'Allow photo library access to select a photo.' }),
                );
                return;
            }
            const picked = await ImagePicker.launchImageLibraryAsync({
                mediaTypes: ['images'],
                quality: 0.9,
            });
            if (picked.canceled || !picked.assets?.[0]?.uri) return;

            setDerivingPhoto(true);
            const res = await deriveMannequinFromPhoto(
                {
                    photoUri: picked.assets[0].uri,
                    heightCm: parseInt(heightCm, 10) || undefined,
                    weightKg: parseInt(weightKg, 10) || undefined,
                    bodyType,
                    gender,
                    useVlmRefinement: true,
                },
                { allowOfflineFallback: true, fallbackToEdgeProxy: true },
            );

            const spec = res.mannequinSpec;
            setDerivedSpec(spec);

            const nextHeight = String(Math.round(spec.estimatedMeasurementsCm.heightCm || parseInt(heightCm, 10) || 175));
            const nextBodyType = (spec.bodyType || bodyType) as BodyTypeId;
            const nextGender: "male" | "female" = spec.genderPresentation === 'female' ? 'female' : spec.genderPresentation === 'male' ? 'male' : gender;

            setHeightCm(nextHeight);
            setBodyType(nextBodyType);
            setGender(nextGender);
            setMeasurements(nextHeight, weightKg, nextBodyType);
            setStoreGender(nextGender);

            let profileId = activeProfile?.id;
            if (!profileId) {
                profileId = createProfile(user?.id || 'local-user').id;
            }
            setMannequinSpec(profileId, spec);
            void Haptics.notificationAsync(Haptics.NotificationFeedbackType.Success);
        } catch (err) {
            Alert.alert(t('common.error'), err instanceof Error ? err.message : 'Photo derivation failed.');
        } finally {
            setDerivingPhoto(false);
        }
    }, [heightCm, weightKg, bodyType, gender, activeProfile?.id, createProfile, setMannequinSpec, setMeasurements, setStoreGender, t, user?.id]);

    const handleContinue = () => {
        // Save back to store
        setMeasurements(heightCm, weightKg, bodyType);
        setStoreGender(gender);

        const hVal = parseInt(heightCm, 10);
        const wVal = parseInt(weightKg, 10);
        if (Number.isFinite(hVal) && hVal >= 80 && hVal <= 250) {
            const profileId = activeProfile?.id ?? createProfile(user?.id || 'local-user').id;
            setBpHeight(profileId, hVal, derivedSpec && derivedSpec.derivationMethod !== 'fallback_default' ? 'photo_mannequin_v1' : 'manual');
            if (Number.isFinite(wVal) && wVal >= 20 && wVal <= 300) setBpWeight(profileId, wVal);
            setBpBodyType(profileId, bodyType);
            setBpGender(profileId, gender);
            if (!derivedSpec) {
                setMannequinSpec(profileId, previewSpec);
            }
        }
        
        Haptics.notificationAsync(Haptics.NotificationFeedbackType.Success);
        
        if (navigation.canGoBack()) {
            navigation.goBack();
        } else {
            navigation.navigate('MannequinTryOn', { sourceScreen: 'CreateAvatar' });
        }
    };

    const handleHeightChange = (text: string) => {
        const clean = text.replace(/[^0-9]/g, '');
        if (clean.length <= 3) {
            setDerivedSpec(null);
            setHeightCm(clean);
            setMeasurements(clean, weightKg, bodyType);
        }
    };

    const handleWeightChange = (text: string) => {
        const clean = text.replace(/[^0-9]/g, '');
        if (clean.length <= 3) {
            setDerivedSpec(null);
            setWeightKg(clean);
            setMeasurements(heightCm, clean, bodyType);
        }
    };

    const handleBodyTypeChange = (bt: BodyTypeId) => {
        setDerivedSpec(null);
        setBodyType(bt);
        setMeasurements(heightCm, weightKg, bt);
    };

    return (
        <KeyboardAvoidingView
            style={styles.container}
            behavior={Platform.OS === "ios" ? "padding" : "height"}
        >
            <LinearGradient
                colors={['#F6FAFF', '#EEF4FF', '#FFFFFF']}
                style={StyleSheet.absoluteFill}
                pointerEvents="none"
            />
            <View pointerEvents="none" style={styles.backgroundOrbTop} />
            <View pointerEvents="none" style={styles.backgroundOrbBottom} />
            <SafeAreaView style={styles.safeArea}>
                {/* Header — fixed above scroll */}
                <View style={styles.header}>
                    <TouchableOpacity
                        style={styles.backButton}
                        onPress={() => navigation.goBack()}
                        hitSlop={{ top: 12, bottom: 12, left: 12, right: 12 }}
                    >
                        <Ionicons name="arrow-back" size={22} color={LiquidGlass2026Theme.colors.text.primary} />
                    </TouchableOpacity>
                    <View style={styles.headerCenter}>
                        <ScaledText style={styles.headerTitle}>{t('createAvatar.title')}</ScaledText>
                        <ScaledText style={styles.headerSubtitle}>{t('createAvatar.subtitle')}</ScaledText>
                    </View>
                    <View style={{ width: 44 }} />
                </View>

                {/* Single scrollable area: mannequin + controls */}
                <ScrollView
                    style={styles.controlsScroll}
                    showsVerticalScrollIndicator={false}
                    contentContainerStyle={styles.controlsContent}
                    keyboardShouldPersistTaps="handled"
                    keyboardDismissMode="on-drag"
                >
                    {/* Live Parametric Mannequin Preview */}
                    <View style={styles.mannequinViewer}>
                        <View style={styles.mannequinPlaceholder}>
                            <MannequinCanvas
                                testID="createAvatar-mannequin-canvas"
                                mannequinSpec={previewSpec}
                                width={270}
                                height={360}
                                emptyLabel=""
                            />
                        </View>
                        <View style={styles.mannequinOverlay}>
                            <BlurView intensity={30} tint="light" style={styles.mannequinOverlayInner}>
                                <Ionicons name="body-outline" size={14} color="rgba(0,0,0,0.5)" />
                                <ScaledText style={styles.mannequinOverlayText}>
                                    {heightCm}cm • {weightKg}kg • {BODY_TYPES.find(b => b.id === bodyType)?.label}
                                </ScaledText>
                            </BlurView>
                        </View>
                    </View>

                    {/* Primary Photo Derivation & Try-On Actions */}
                    <View style={styles.photoDeriveRow}>
                        <TouchableOpacity
                            testID="createAvatarUploadPhotoBtn"
                            style={styles.photoDeriveButton}
                            onPress={() => void handleUploadPhotoToDerive()}
                            disabled={derivingPhoto}
                            activeOpacity={0.85}
                            accessibilityRole="button"
                        >
                            {derivingPhoto ? (
                                <ActivityIndicator size="small" color="#FFFFFF" />
                            ) : (
                                <Ionicons name="camera-outline" size={18} color="#FFFFFF" />
                            )}
                            <ScaledText style={styles.photoDeriveButtonText}>
                                {derivingPhoto
                                    ? t('mannequinTryOn.analyzingPhoto', { defaultValue: 'Deriving...' })
                                    : t('createAvatar.uploadPhotoDerive', { defaultValue: 'Upload Photo to Derive Mannequin' })}
                            </ScaledText>
                        </TouchableOpacity>
                        <TouchableOpacity
                            testID="createAvatarTryOnBtn"
                            style={styles.tryOnOpenButton}
                            onPress={() => navigation.navigate('MannequinTryOn', { sourceScreen: 'CreateAvatar' })}
                            activeOpacity={0.85}
                            accessibilityRole="button"
                        >
                            <Ionicons name="shirt-outline" size={18} color="#173A65" />
                            <ScaledText style={styles.tryOnOpenButtonText}>
                                {t('createAvatar.openTryOn', { defaultValue: 'Try-On' })}
                            </ScaledText>
                        </TouchableOpacity>
                    </View>

                    {/* Controls — directly below mannequin */}
                    <View style={styles.sheetHandle} />

                            <ScaledText style={styles.sectionTitle}>{t('createAvatar.bodyMeasurements')}</ScaledText>
                                <View style={styles.slidersContainer}>
                                    {/* Height Input */}
                                    <View style={styles.sliderCard}>
                                        <View style={styles.sliderHeader}>
                                            <View style={styles.measurementIconRow}>
                                                <View style={styles.measurementIcon}>
                                                    <Ionicons name="resize-outline" size={18} color="#fff" />
                                                </View>
                                                <ScaledText style={styles.measurementLabel}>{t('createAvatar.height')}</ScaledText>
                                            </View>
                                            <View style={styles.inputWrapper}>
                                                <TextInput
                                                    style={styles.measurementInput}
                                                    value={heightCm}
                                                    onChangeText={handleHeightChange}
                                                    keyboardType="number-pad"
                                                    maxLength={3}
                                                    returnKeyType="done"
                                                    onSubmitEditing={Keyboard.dismiss}
                                                />
                                                <ScaledText style={styles.inputUnit}>{t('createAvatar.cm')}</ScaledText>
                                            </View>
                                        </View>
                                        <ScaledText style={styles.inputHint}>{t('createAvatar.heightRange')}</ScaledText>
                                    </View>

                                    {/* Weight Input */}
                                    <View style={styles.sliderCard}>
                                        <View style={styles.sliderHeader}>
                                            <View style={styles.measurementIconRow}>
                                                <View style={[styles.measurementIcon, { backgroundColor: '#4A5568' }]}>
                                                    <Ionicons name="scale-outline" size={18} color="#fff" />
                                                </View>
                                                <ScaledText style={styles.measurementLabel}>{t('createAvatar.weight')}</ScaledText>
                                            </View>
                                            <View style={styles.inputWrapper}>
                                                <TextInput
                                                    style={styles.measurementInput}
                                                    value={weightKg}
                                                    onChangeText={handleWeightChange}
                                                    keyboardType="number-pad"
                                                    maxLength={3}
                                                    returnKeyType="done"
                                                    onSubmitEditing={Keyboard.dismiss}
                                                />
                                                <ScaledText style={styles.inputUnit}>{t('createAvatar.kg')}</ScaledText>
                                            </View>
                                        </View>
                                        <ScaledText style={styles.inputHint}>{t('createAvatar.weightRange')}</ScaledText>
                                    </View>
                                </View>

                                {/* Body Type Selection */}
                                <ScaledText style={[styles.sectionTitle, { marginTop: 20 }]}>{t('createAvatar.bodyType')}</ScaledText>
                                <View style={styles.bodyTypeGrid}>
                                    {BODY_TYPES.map((bt) => {
                                        const isActive = bodyType === bt.id;
                                        return (
                                            <TouchableOpacity
                                                key={bt.id}
                                                style={[
                                                    styles.bodyTypeChip,
                                                    isActive && styles.bodyTypeChipActive,
                                                ]}
                                                onPress={() => {
                                                    Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Light);
                                                    handleBodyTypeChange(bt.id);
                                                }}
                                                activeOpacity={0.7}
                                            >
                                                <Ionicons
                                                    name={bt.icon as any}
                                                    size={20}
                                                    color={isActive ? "#fff" : LiquidGlass2026Theme.colors.text.secondary}
                                                />
                                                <ScaledText style={[
                                                    styles.bodyTypeLabel,
                                                    isActive && styles.bodyTypeLabelActive,
                                                ]}>
                                                    {bt.label}
                                                </ScaledText>
                                                <ScaledText style={[
                                                    styles.bodyTypeDesc,
                                                    isActive && styles.bodyTypeDescActive,
                                                ]}>
                                                    {bt.desc}
                                                </ScaledText>
                                            </TouchableOpacity>
                                        );
                                    })}
                                </View>

                                {/* BMI Info Badge */}
                                {heightCm && weightKg && parseInt(heightCm) > 0 && parseInt(weightKg) > 0 && (
                                    <View style={styles.bmiCard}>
                                        <View style={styles.bmiRow}>
                                            <ScaledText style={styles.bmiLabel}>{t('createAvatar.bmi')}</ScaledText>
                                            <ScaledText style={styles.bmiValue}>
                                                {(parseInt(weightKg) / Math.pow(parseInt(heightCm) / 100, 2)).toFixed(1)}
                                            </ScaledText>
                                        </View>
                                        <ScaledText style={styles.bmiDesc}>
                                            {(() => {
                                                const bmi = parseInt(weightKg) / Math.pow(parseInt(heightCm) / 100, 2);
                                                if (bmi < 18.5) return t('createAvatar.underweight');
                                                if (bmi < 25) return t('createAvatar.normalWeight');
                                                if (bmi < 30) return t('createAvatar.overweight');
                                                return t('createAvatar.obese');
                                            })()}
                                        </ScaledText>
                                    </View>
                                )}
                </ScrollView>

                {/* Floating Save Button */}
                <View style={styles.floatingActionContainer}>
                    <BlurView intensity={20} tint="light" style={styles.fabGlass}>
                        <TouchableOpacity
                            style={styles.continueButton}
                            onPress={handleContinue}
                            activeOpacity={0.85}
                        >
                            <Ionicons name="checkmark-circle-outline" size={22} color="#fff" style={{ marginRight: 8 }} />
                            <ScaledText style={styles.continueButtonText}>{t('createAvatar.saveBodyModel')}</ScaledText>
                        </TouchableOpacity>
                    </BlurView>
                </View>
            </SafeAreaView>
        </KeyboardAvoidingView>
    );
}

const styles = StyleSheet.create({
    container: {
        flex: 1,
        backgroundColor: LiquidGlass2026Theme.colors.background.secondary,
    },
    backgroundOrbTop: {
        position: 'absolute',
        top: -100,
        right: -80,
        width: 280,
        height: 280,
        borderRadius: 140,
        backgroundColor: 'rgba(188, 210, 245, 0.42)',
    },
    backgroundOrbBottom: {
        position: 'absolute',
        left: -120,
        bottom: 140,
        width: 300,
        height: 300,
        borderRadius: 150,
        backgroundColor: 'rgba(216, 229, 252, 0.34)',
    },
    safeArea: {
        flex: 1,
    },

    // ── Header ────────────────────────────────────
    header: {
        flexDirection: "row",
        alignItems: "center",
        justifyContent: "space-between",
        paddingHorizontal: 20,
        paddingTop: 8,
        paddingBottom: 4,
        zIndex: 10,
    },
    backButton: {
        width: 44,
        height: 44,
        borderRadius: 22,
        backgroundColor: "rgba(255,255,255,0.9)",
        borderWidth: 1,
        borderColor: "rgba(24,58,103,0.08)",
        alignItems: "center",
        justifyContent: "center",
        shadowColor: "#173A65",
        shadowOffset: { width: 0, height: 6 },
        shadowOpacity: 0.06,
        shadowRadius: 12,
        elevation: 2,
    },
    headerCenter: {
        alignItems: "center",
    },
    headerTitle: {
        fontSize: 18,
        fontWeight: "700",
        color: LiquidGlass2026Theme.colors.text.primary,
        letterSpacing: -0.3,
    },
    headerSubtitle: {
        fontSize: 12,
        fontWeight: "500",
        color: LiquidGlass2026Theme.colors.text.tertiary,
        marginTop: 2,
    },

    // ── 3D Viewer ─────────────────────────────────
    mannequinViewer: {
        height: 410,
        zIndex: 1,
        overflow: "hidden",
        borderRadius: 30,
        marginHorizontal: 16,
        backgroundColor: 'rgba(255,255,255,0.88)',
        borderWidth: 1,
        borderColor: 'rgba(24,58,103,0.08)',
        shadowColor: '#173A65',
        shadowOffset: { width: 0, height: 10 },
        shadowOpacity: 0.08,
        shadowRadius: 20,
        elevation: 4,
    },
    photoDeriveRow: {
        flexDirection: 'row',
        gap: 10,
        marginTop: 14,
        marginBottom: 8,
    },
    photoDeriveButton: {
        flex: 1,
        minHeight: 48,
        borderRadius: 18,
        backgroundColor: '#173A65',
        flexDirection: 'row',
        alignItems: 'center',
        justifyContent: 'center',
        gap: 8,
        paddingHorizontal: 14,
    },
    photoDeriveButtonText: {
        color: '#FFFFFF',
        fontSize: 13,
        fontWeight: '700',
    },
    tryOnOpenButton: {
        minHeight: 48,
        borderRadius: 18,
        backgroundColor: '#FFFFFF',
        borderWidth: 1,
        borderColor: 'rgba(23,58,101,0.18)',
        flexDirection: 'row',
        alignItems: 'center',
        justifyContent: 'center',
        gap: 6,
        paddingHorizontal: 14,
    },
    tryOnOpenButtonText: {
        color: '#173A65',
        fontSize: 13,
        fontWeight: '700',
    },
    mannequinPlaceholder: {
        width: '100%',
        height: '100%',
        alignItems: 'center',
        justifyContent: 'center',
    },
    mannequinOverlay: {
        position: "absolute",
        bottom: 12,
        alignSelf: "center",
        borderRadius: 20,
        overflow: "hidden",
    },
    mannequinOverlayInner: {
        flexDirection: "row",
        alignItems: "center",
        paddingHorizontal: 14,
        paddingVertical: 6,
        gap: 6,
        backgroundColor: "rgba(255,255,255,0.7)",
    },
    mannequinOverlayText: {
        fontSize: 12,
        fontWeight: "500",
        color: "rgba(0,0,0,0.6)",
    },

    sheetHandle: {
        width: 44,
        height: 5,
        borderRadius: 3,
        backgroundColor: "rgba(0,0,0,0.12)",
        alignSelf: "center",
        marginBottom: 16,
    },
    controlsScroll: {
        flex: 1,
    },
    controlsContent: {
        paddingHorizontal: 20,
        paddingTop: 8,
        paddingBottom: 110,
    },

    // ── Section titles ────────────────────────────
    sectionTitle: {
        fontSize: 16,
        fontWeight: "700",
        color: LiquidGlass2026Theme.colors.text.primary,
        marginBottom: 12,
        letterSpacing: -0.2,
    },

    // ── Measurement inputs ─────────────────────────
    slidersContainer: {
        gap: 16,
    },
    sliderCard: {
        backgroundColor: "rgba(255,255,255,0.75)",
        borderRadius: 24,
        padding: 16,
        borderWidth: 1,
        borderColor: "rgba(24,58,103,0.08)",
        shadowColor: "#173A65",
        shadowOffset: { width: 0, height: 8 },
        shadowOpacity: 0.05,
        shadowRadius: 14,
        elevation: 3,
    },
    sliderHeader: {
        flexDirection: "row",
        justifyContent: "space-between",
        alignItems: "center",
        marginBottom: 4,
    },
    inputWrapper: {
        flexDirection: "row",
        alignItems: "center",
        backgroundColor: "rgba(10,25,49,0.06)",
        borderRadius: 12,
        paddingHorizontal: 12,
        paddingVertical: 4,
        borderWidth: 1.5,
        borderColor: "rgba(10,25,49,0.12)",
    },
    measurementInput: {
        fontSize: 22,
        fontWeight: "800",
        color: LiquidGlass2026Theme.colors.text.primary,
        letterSpacing: -0.5,
        minWidth: 50,
        textAlign: "right",
        padding: 0,
    },
    inputUnit: {
        fontSize: 14,
        fontWeight: "600",
        color: LiquidGlass2026Theme.colors.text.secondary,
        marginLeft: 4,
    },
    inputHint: {
        fontSize: 11,
        fontWeight: "500",
        color: LiquidGlass2026Theme.colors.text.tertiary,
        marginTop: 6,
    },
    measurementIconRow: {
        flexDirection: "row",
        alignItems: "center",
        gap: 8,
    },
    measurementIcon: {
        width: 32,
        height: 32,
        borderRadius: 10,
        backgroundColor: "#0A1931",
        alignItems: "center",
        justifyContent: "center",
    },
    measurementLabel: {
        fontSize: 14,
        fontWeight: "600",
        color: LiquidGlass2026Theme.colors.text.secondary,
    },

    // ── Body type grid ────────────────────────────
    bodyTypeGrid: {
        flexDirection: "row",
        flexWrap: "wrap",
        gap: 8,
    },
    bodyTypeChip: {
        width: (width - 40 - 8) / 2,
        backgroundColor: "rgba(255,255,255,0.7)",
        borderRadius: 20,
        padding: 12,
        alignItems: "center",
        borderWidth: 1,
        borderColor: "rgba(24,58,103,0.08)",
    },
    bodyTypeChipActive: {
        backgroundColor: "#173A65",
        borderColor: "#173A65",
        shadowColor: "#173A65",
        shadowOffset: { width: 0, height: 4 },
        shadowOpacity: 0.2,
        shadowRadius: 10,
        elevation: 4,
    },
    bodyTypeLabel: {
        fontSize: 12,
        fontWeight: "700",
        color: LiquidGlass2026Theme.colors.text.primary,
        marginTop: 6,
    },
    bodyTypeLabelActive: {
        color: "#fff",
    },
    bodyTypeDesc: {
        fontSize: 9,
        fontWeight: "500",
        color: LiquidGlass2026Theme.colors.text.tertiary,
        marginTop: 3,
        textAlign: "center",
    },
    bodyTypeDescActive: {
        color: "rgba(255,255,255,0.7)",
    },

    // ── BMI card ──────────────────────────────────
    bmiCard: {
        marginTop: 16,
        backgroundColor: "rgba(10,25,49,0.05)",
        borderRadius: 16,
        padding: 14,
        flexDirection: "row",
        alignItems: "center",
        justifyContent: "space-between",
    },
    bmiRow: {
        flexDirection: "row",
        alignItems: "baseline",
        gap: 8,
    },
    bmiLabel: {
        fontSize: 13,
        fontWeight: "600",
        color: LiquidGlass2026Theme.colors.text.secondary,
    },
    bmiValue: {
        fontSize: 22,
        fontWeight: "800",
        color: LiquidGlass2026Theme.colors.text.primary,
    },
    bmiDesc: {
        fontSize: 13,
        fontWeight: "600",
        color: LiquidGlass2026Theme.colors.text.tertiary,
    },

    // ── Floating action ───────────────────────────
    floatingActionContainer: {
        position: "absolute",
        bottom: Platform.OS === "ios" ? 34 : 24,
        left: 20,
        right: 20,
        borderRadius: 30,
        overflow: "hidden",
        shadowColor: "#0A1931",
        shadowOffset: { width: 0, height: 10 },
        shadowOpacity: 0.2,
        shadowRadius: 24,
        elevation: 10,
    },
    fabGlass: {
        padding: 5,
        backgroundColor: "rgba(255,255,255,0.3)",
    },
    continueButton: {
        backgroundColor: "#173A65",
        height: 56,
        borderRadius: 28,
        flexDirection: "row",
        alignItems: "center",
        justifyContent: "center",
    },
    continueButtonText: {
        color: "#FFFFFF",
        fontSize: 16,
        fontWeight: "700",
        letterSpacing: 0.2,
    },
});
