/**
 * WearLogButton — One-tap "Wearing this today" button
 *
 * Part of the behavioral loop: Suggest → Wear → Log → Learn
 * Logs the wear, increments streak, and provides haptic feedback.
 */

import React, { useState, useEffect, useCallback } from 'react';
import { TouchableOpacity, StyleSheet, View, ActivityIndicator } from 'react-native'
import { ScaledText } from './ui/ScaledText';
import { Ionicons } from '@expo/vector-icons';
import { useTranslation } from 'react-i18next';
import * as Haptics from 'expo-haptics';
import Animated, {
    useSharedValue,
    useAnimatedStyle,
    withSpring,
    withSequence,
    withTiming,
} from 'react-native-reanimated';
import { LiquidGlass2026Theme } from '../constants/LiquidGlass2026Theme';
import useWardrobeStore from '../store/wardrobeStore';
import type { Occasion } from '../src/types/domain';

const { colors, spacing, radius, typography } = LiquidGlass2026Theme;

interface WearLogButtonProps {
    itemIds: string[];
    outfitId?: string;
    occasion?: Occasion | string;
    weather?: { temp: number; condition: string };
    variant?: 'full' | 'compact';
    disabled?: boolean;
    testID?: string;
    onLogged?: () => void;
}

const WearLogButton: React.FC<WearLogButtonProps> = ({
    itemIds,
    outfitId,
    occasion,
    weather,
    variant = 'full',
    disabled = false,
    testID,
    onLogged,
}) => {
    const { t } = useTranslation();
    const [isLogged, setIsLogged] = useState(false);
    const [isLogging, setIsLogging] = useState(false);
    const scale = useSharedValue(1);

    const logWear = useWardrobeStore((state) => state.logWear);
    const streak = useWardrobeStore((state) => state.streak);

    useEffect(() => {
        setIsLogged(false);
    }, [outfitId]);

    const handlePress = useCallback(() => {
        if (disabled || isLogged || isLogging) return;

        setIsLogging(true);

        // Haptic feedback
        void Haptics.notificationAsync(Haptics.NotificationFeedbackType.Success).catch(() => {});

        // Bounce animation
        scale.value = withSequence(
            withSpring(0.9, { damping: 15, stiffness: 400 }),
            withSpring(1.1, { damping: 15, stiffness: 400 }),
            withSpring(1, { damping: 15, stiffness: 400 })
        );

        // Log the wear
        logWear(itemIds, occasion, weather);

        setIsLogging(false);
        setIsLogged(true);
        onLogged?.();
    }, [disabled, itemIds, occasion, weather, isLogged, isLogging, logWear, onLogged, scale]);

    const animatedStyle = useAnimatedStyle(() => ({
        transform: [{ scale: scale.value }],
    }));

    if (variant === 'compact') {
        return (
            <Animated.View style={animatedStyle}>
                <TouchableOpacity
                    testID={testID}
                    style={[
                        styles.compactButton,
                        isLogged && styles.loggedButton,
                        disabled && !isLogged && styles.disabledButton,
                    ]}
                    onPress={handlePress}
                    disabled={disabled || isLogged}
                    activeOpacity={0.7}
                    accessibilityRole="button"
                    accessibilityLabel={
                        isLogged
                            ? t('wearLog.logged', { streak: Math.max(1, streak) })
                            : t('wearLog.wearingToday')
                    }
                    accessibilityState={{ selected: isLogged, disabled: disabled || isLogged }}
                >
                    <Ionicons
                        name={isLogged ? 'checkmark-circle' : 'shirt-outline'}
                        size={20}
                        color={isLogged ? '#FFF' : disabled ? colors.text.tertiary : colors.text.primary}
                    />
                </TouchableOpacity>
            </Animated.View>
        );
    }

    return (
        <Animated.View style={animatedStyle}>
            <TouchableOpacity
                testID={testID}
                style={[styles.fullButton, isLogged && styles.loggedButton, disabled && !isLogged && styles.disabledButton]}
                onPress={handlePress}
                disabled={disabled || isLogged}
                activeOpacity={0.8}
                accessibilityRole="button"
                accessibilityLabel={
                    isLogged
                        ? t('wearLog.logged', { streak: streak + 1 })
                        : t('wearLog.wearingToday')
                }
                accessibilityState={{ selected: isLogged, disabled: disabled || isLogged }}
            >
                {isLogging ? (
                    <ActivityIndicator size="small" color="#FFF" />
                ) : (
                    <>
                        <Ionicons
                            name={isLogged ? 'checkmark-circle' : 'shirt-outline'}
                            size={22}
                            color={isLogged ? '#FFF' : colors.text.primary}
                        />
                        <ScaledText style={[styles.buttonText, isLogged && styles.loggedText]}>
                            {isLogged
                                ? t('wearLog.logged', { streak: streak + 1 })
                                : t('wearLog.wearingToday')}
                        </ScaledText>
                    </>
                )}
            </TouchableOpacity>
        </Animated.View>
    );
};

const styles = StyleSheet.create({
    fullButton: {
        flexDirection: 'row',
        alignItems: 'center',
        justifyContent: 'center',
        backgroundColor: colors.glass.frosted,
        paddingVertical: spacing.md,
        paddingHorizontal: spacing.lg,
        borderRadius: radius.pill,
        borderWidth: 1,
        borderColor: colors.border.glass,
        gap: spacing.sm,
    },
    compactButton: {
        width: 44,
        height: 44,
        borderRadius: 22,
        backgroundColor: colors.glass.frosted,
        alignItems: 'center',
        justifyContent: 'center',
        borderWidth: 1,
        borderColor: colors.border.glass,
    },
    loggedButton: {
        backgroundColor: '#22C55E',
        borderColor: '#22C55E',
    },
    disabledButton: {
        opacity: 0.45,
    },
    buttonText: {
        ...typography.scale.labelLarge,
        color: colors.text.primary,
        fontWeight: '600',
    },
    loggedText: {
        color: '#FFF',
    },
});

export default WearLogButton;
