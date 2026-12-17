/**
 * TypingIndicator — Animated dots shown while AI is thinking.
 */

import React, { useEffect } from 'react';
import { View, StyleSheet } from 'react-native';
import Animated, {
  Easing,
  cancelAnimation,
  useAnimatedStyle,
  useReducedMotion,
  useSharedValue,
  withDelay,
  withRepeat,
  withSequence,
  withTiming,
} from 'react-native-reanimated';

export interface TypingIndicatorProps {
  color?: string;
}

const DOT_DELAYS = [0, 140, 280] as const;

interface TypingDotProps {
  color: string;
  delay: number;
  reducedMotion: boolean;
}

const TypingDot: React.FC<TypingDotProps> = ({ color, delay, reducedMotion }) => {
  const progress = useSharedValue(0);

  useEffect(() => {
    const halfDuration = reducedMotion ? 560 : 380;
    progress.value = 0;
    progress.value = withDelay(
      delay,
      withRepeat(
        withSequence(
          withTiming(1, { duration: halfDuration, easing: Easing.inOut(Easing.sin) }),
          withTiming(0, { duration: halfDuration, easing: Easing.inOut(Easing.sin) }),
        ),
        -1,
        false,
      ),
    );

    return () => {
      cancelAnimation(progress);
    };
  }, [delay, progress, reducedMotion]);

  const dotStyle = useAnimatedStyle(() => {
    const p = progress.value;
    const opacity = 0.45 + 0.55 * p;
    if (reducedMotion) {
      return {
        opacity,
        transform: [{ translateY: 0 }, { scale: 1 }],
      };
    }
    return {
      opacity,
      transform: [
        { translateY: -5 * p },
        { scale: 0.9 + 0.18 * p },
      ],
    };
  }, [reducedMotion]);

  return <Animated.View style={[styles.dot, { backgroundColor: color }, dotStyle]} />;
};

export const TypingIndicator: React.FC<TypingIndicatorProps> = ({ color = '#6B7280' }) => {
  const reducedMotion = Boolean(useReducedMotion());

  return (
    <View style={styles.container}>
      {DOT_DELAYS.map((delay) => (
        <TypingDot
          key={delay}
          color={color}
          delay={delay}
          reducedMotion={reducedMotion}
        />
      ))}
    </View>
  );
};

const styles = StyleSheet.create({
  container: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 4,
    paddingVertical: 8,
    paddingHorizontal: 12,
  },
  dot: {
    width: 6,
    height: 6,
    borderRadius: 3,
  },
});

export default TypingIndicator;
