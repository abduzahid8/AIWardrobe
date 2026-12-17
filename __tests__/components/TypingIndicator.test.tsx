import React from 'react';
import { StyleSheet, View } from 'react-native';
import { render } from '@testing-library/react-native';

const mockUseReducedMotion = jest.fn(() => false);
const mockCancelAnimation = jest.fn();
const mockWithRepeat = jest.fn((animation: unknown) => animation);
const mockWithDelay = jest.fn((_delay: number, animation: unknown) => animation);
const mockWithSequence = jest.fn((...animations: unknown[]) => animations[animations.length - 1]);
const mockWithTiming = jest.fn((toValue: number, _config?: Record<string, unknown>) => toValue);

jest.mock('react-native-reanimated', () => {
  const ReactActual = require('react');
  const { View: RNView } = require('react-native');
  return {
    __esModule: true,
    default: {
      View: RNView,
    },
    Easing: {
      sin: jest.fn(),
      inOut: jest.fn(() => jest.fn()),
    },
    cancelAnimation: (sv: unknown) => mockCancelAnimation(sv),
    useAnimatedStyle: (fn: () => Record<string, unknown>) => fn(),
    useReducedMotion: () => mockUseReducedMotion(),
    useSharedValue: <T,>(initial: T) => ReactActual.useRef({ value: initial }).current,
    withDelay: (delay: number, animation: unknown) => mockWithDelay(delay, animation),
    withRepeat: (animation: unknown) => mockWithRepeat(animation),
    withSequence: (...animations: unknown[]) => mockWithSequence(...animations),
    withTiming: (toValue: number, config?: Record<string, unknown>) =>
      mockWithTiming(toValue, config),
  };
});

import TypingIndicator from '../../features/outfit-ai/components/TypingIndicator';

describe('TypingIndicator', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    mockUseReducedMotion.mockReturnValue(false);
  });

  it('renders 3 animated dots with the default and custom color prop', () => {
    const defaultView = render(<TypingIndicator />);
    const defaultViews = defaultView.UNSAFE_getAllByType(View);
    // 1 container + 3 dots
    expect(defaultViews).toHaveLength(4);
    const defaultDots = defaultViews.slice(1);
    for (const dot of defaultDots) {
      expect(StyleSheet.flatten(dot.props.style)).toMatchObject({
        backgroundColor: '#6B7280',
        width: 6,
        height: 6,
      });
    }

    expect(mockWithDelay.mock.calls.map(([delay]) => delay)).toEqual([0, 140, 280]);
    expect(mockWithTiming).toHaveBeenCalledWith(1, expect.objectContaining({ duration: 380 }));

    const customView = render(<TypingIndicator color="#2B5CE9" />);
    const customDots = customView.UNSAFE_getAllByType(View).slice(1);
    expect(customDots).toHaveLength(3);
    for (const dot of customDots) {
      expect(StyleSheet.flatten(dot.props.style)).toMatchObject({
        backgroundColor: '#2B5CE9',
      });
    }
  });

  it('respects useReducedMotion() with gentle opacity-only pulse and no bounce', () => {
    mockUseReducedMotion.mockReturnValue(true);

    const view = render(<TypingIndicator color="#0A1931" />);
    const dots = view.UNSAFE_getAllByType(View).slice(1);
    expect(dots).toHaveLength(3);

    for (const dot of dots) {
      expect(StyleSheet.flatten(dot.props.style)).toMatchObject({
        backgroundColor: '#0A1931',
        transform: [{ translateY: 0 }, { scale: 1 }],
      });
    }

    expect(mockWithTiming).toHaveBeenCalledWith(1, expect.objectContaining({ duration: 560 }));
  });

  it('calls cancelAnimation for all 3 dots on unmount', () => {
    const view = render(<TypingIndicator />);
    mockCancelAnimation.mockClear();

    view.unmount();

    expect(mockCancelAnimation).toHaveBeenCalledTimes(3);
  });
});
