import React, { useRef } from 'react';
import { Pressable, StyleSheet, Text, View } from 'react-native';
import { useTranslation } from 'react-i18next';
import { adjustFit, readFit, type Fit } from '../services/mannequinFit';
import type { BodySpec3D, TryOnFitIntent, TryOnTuckPolicy } from '../types/mannequin';

const fieldConfigs = [
  { key: 'height', titleKey: 'mannequinTryOn.fit.height', labelsKey: 'mannequinTryOn.fit.heightLabels', count: 3 },
  {
    key: 'shoulders',
    titleKey: 'mannequinTryOn.fit.shoulders',
    labelsKey: 'mannequinTryOn.fit.shouldersLabels',
    count: 3,
  },
  { key: 'taper', titleKey: 'mannequinTryOn.fit.taper', labelsKey: 'mannequinTryOn.fit.taperLabels', count: 3 },
  { key: 'build', titleKey: 'mannequinTryOn.fit.build', labelsKey: 'mannequinTryOn.fit.buildLabels', count: 4 },
] as const;

const FIT_CUT_OPTIONS: readonly TryOnFitIntent[] = ['auto', 'slim', 'regular', 'relaxed', 'oversized'];
const TUCK_POLICY_OPTIONS: readonly TryOnTuckPolicy[] = ['auto', 'tucked', 'untucked'];

function Slider({
  fieldKey,
  title,
  labels,
  value,
  set,
}: {
  fieldKey: (typeof fieldConfigs)[number]['key'];
  title: string;
  labels: string[];
  value: number;
  set: (n: number) => void;
}) {
  const max = labels.length - 1;
  const width = useRef(0);
  function move(x: number) {
    if (!width.current) return;
    const n = Math.min(max, Math.max(0, Math.round((x * max) / width.current)));
    if (n !== value) set(n);
  }
  return (
    <View style={s.slider}>
      <View style={s.row}>
        <Text style={s.label}>{title}</Text>
        <Text style={s.value}>{labels[value] ?? ''}</Text>
      </View>
      <View
        accessible
        accessibilityRole="adjustable"
        accessibilityLabel={title}
        accessibilityValue={{ min: 0, max, now: value, text: labels[value] ?? '' }}
        accessibilityActions={[{ name: 'increment' }, { name: 'decrement' }]}
        onAccessibilityAction={(e) =>
          set(Math.max(0, Math.min(max, value + (e.nativeEvent.actionName === 'increment' ? 1 : -1))))
        }
        testID={'fit-' + fieldKey}
        style={s.track}
        onLayout={(e) => {
          width.current = e.nativeEvent.layout.width;
        }}
        onStartShouldSetResponder={() => true}
        onResponderGrant={(e) => move(e.nativeEvent.locationX)}
        onResponderMove={(e) => move(e.nativeEvent.locationX)}
        onResponderTerminationRequest={() => false}
      >
        <View pointerEvents="none" style={s.line} />
        <View
          pointerEvents="none"
          style={[s.line, s.fill, { width: ((100 * value) / max + '%') as `${number}%` }]}
        />
        {labels.map((label, index) => (
          <View
            pointerEvents="none"
            key={`${fieldKey}-${index}-${label}`}
            style={[
              s.dot,
              { left: ((100 * index) / max + '%') as `${number}%` },
              index <= value && s.fill,
              index === value && s.thumb,
            ]}
          />
        ))}
      </View>
    </View>
  );
}

export default function MannequinFitControls({
  spec,
  onChange,
  fitIntent = 'auto',
  onChangeFitIntent,
  tuckPolicy = 'auto',
  onChangeTuckPolicy,
}: {
  spec: BodySpec3D;
  onChange: (next: BodySpec3D) => void;
  fitIntent?: TryOnFitIntent;
  onChangeFitIntent?: (next: TryOnFitIntent) => void;
  tuckPolicy?: TryOnTuckPolicy;
  onChangeTuckPolicy?: (next: TryOnTuckPolicy) => void;
}) {
  const { t } = useTranslation();
  const fit = readFit(spec.mannequinBucketId);
  function change(patch: Partial<Fit>) {
    const next = adjustFit(spec, patch);
    if (next !== spec) onChange(next);
  }
  return (
    <View style={s.panel}>
      {fieldConfigs.map((cfg) => {
        const raw = t(cfg.labelsKey, { returnObjects: true }) as unknown;
        const labels = Array.isArray(raw)
          ? raw.map(String)
          : Array.from({ length: cfg.count }, (_, idx) => String(idx));
        return (
          <Slider
            key={cfg.key}
            fieldKey={cfg.key}
            title={t(cfg.titleKey)}
            labels={labels}
            value={fit[cfg.key]}
            set={(n) => change({ [cfg.key]: n })}
          />
        );
      })}

      {onChangeFitIntent && (
        <View style={s.segmentedSection}>
          <Text style={s.label}>{t('mannequinTryOn.fit.fitCut')}</Text>
          <View style={s.pillRow}>
            {FIT_CUT_OPTIONS.map((option) => {
              const selected = fitIntent === option;
              return (
                <Pressable
                  key={option}
                  testID={`fitCut-${option}`}
                  accessibilityRole="button"
                  accessibilityState={{ selected }}
                  onPress={() => onChangeFitIntent(option)}
                  style={[s.pillBtn, selected && s.pillBtnActive]}
                >
                  <Text style={[s.pillText, selected && s.pillTextActive]} numberOfLines={1}>
                    {t(`mannequinTryOn.fit.fitCutOptions.${option}`)}
                  </Text>
                </Pressable>
              );
            })}
          </View>
        </View>
      )}

      {onChangeTuckPolicy && (
        <View style={s.segmentedSection}>
          <Text style={s.label}>{t('mannequinTryOn.fit.topTuck')}</Text>
          <View style={s.pillRow}>
            {TUCK_POLICY_OPTIONS.map((option) => {
              const selected = tuckPolicy === option;
              return (
                <Pressable
                  key={option}
                  testID={`tuckPolicy-${option}`}
                  accessibilityRole="button"
                  accessibilityState={{ selected }}
                  onPress={() => onChangeTuckPolicy(option)}
                  style={[s.pillBtn, selected && s.pillBtnActive]}
                >
                  <Text style={[s.pillText, selected && s.pillTextActive]} numberOfLines={1}>
                    {t(`mannequinTryOn.fit.tuckOptions.${option}`)}
                  </Text>
                </Pressable>
              );
            })}
          </View>
        </View>
      )}
    </View>
  );
}

const s = StyleSheet.create({
  panel: { gap: 14 },
  row: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' },
  label: { fontSize: 14, fontWeight: '600', color: '#152D40' },
  value: { fontSize: 13, fontWeight: '500', color: '#47667B' },
  fill: { backgroundColor: '#122F45' },
  slider: { gap: 6 },
  track: { height: 28, justifyContent: 'center', position: 'relative', marginHorizontal: 10 },
  line: { position: 'absolute', left: 0, right: 0, height: 4, borderRadius: 2, backgroundColor: '#DCE4EA' },
  dot: {
    position: 'absolute',
    width: 10,
    height: 10,
    borderRadius: 5,
    backgroundColor: '#DCE4EA',
    transform: [{ translateX: -5 }],
  },
  thumb: {
    width: 20,
    height: 20,
    borderRadius: 10,
    borderWidth: 3,
    borderColor: '#FFFFFF',
    transform: [{ translateX: -10 }],
  },
  segmentedSection: {
    gap: 8,
    paddingTop: 2,
  },
  pillRow: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    backgroundColor: '#EEF2F5',
    borderRadius: 14,
    padding: 3,
    gap: 3,
  },
  pillBtn: {
    flexGrow: 1,
    paddingHorizontal: 10,
    paddingVertical: 7,
    borderRadius: 11,
    alignItems: 'center',
    justifyContent: 'center',
  },
  pillBtnActive: {
    backgroundColor: '#122F45',
  },
  pillText: {
    fontSize: 12,
    fontWeight: '600',
    color: '#475F70',
  },
  pillTextActive: {
    color: '#FFFFFF',
  },
});
