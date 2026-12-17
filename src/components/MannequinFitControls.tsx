import React, { useRef } from 'react';
import { Pressable, StyleSheet, Text, View } from 'react-native';
import { Ionicons } from '@expo/vector-icons';
import { useTranslation } from 'react-i18next';
import { adjustFit, readFit, type Fit } from '../services/mannequinFit';
import type { BodySpec3D } from '../types/mannequin';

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
            style={[s.dot, index <= value && s.fill, index === value && s.thumb]}
          />
        ))}
      </View>
    </View>
  );
}

export default function MannequinFitControls({
  spec,
  onChange,
  onAnalyzePhoto,
  onAnalyzeCamera,
  busy = false,
}: {
  spec: BodySpec3D;
  onChange: (next: BodySpec3D) => void;
  onAnalyzePhoto?: () => void;
  onAnalyzeCamera?: () => void;
  busy?: boolean;
}) {
  const { t } = useTranslation();
  const fit = readFit(spec.mannequinBucketId);
  function change(patch: Partial<Fit>) {
    const next = adjustFit(spec, patch);
    if (next !== spec) onChange(next);
  }
  return (
    <View style={s.panel}>
      <View style={s.row}>
        <Text style={s.label}>{t('mannequinTryOn.fit.studioModel')}</Text>
        <View style={s.models}>
          {(['male', 'female'] as const).map((model) => (
            <Pressable
              key={model}
              testID={'model-' + model}
              accessibilityRole="button"
              accessibilityState={{ selected: fit.genderModel === model }}
              onPress={() => change({ genderModel: model })}
              style={[s.model, fit.genderModel === model && s.fill]}
            >
              <Text style={[s.label, fit.genderModel === model && s.white]}>
                {t(`mannequinTryOn.${model}`)}
              </Text>
            </Pressable>
          ))}
        </View>
      </View>

      {(onAnalyzePhoto || onAnalyzeCamera) && (
        <View style={s.deriveCard}>
          <Text style={s.deriveTitle}>{t('mannequinTryOn.fit.analyzeFromPhoto')}</Text>
          <Text style={s.help}>{t('mannequinTryOn.fit.analyzeHint')}</Text>
          <View style={s.buttons}>
            {onAnalyzePhoto && (
              <Pressable
                style={s.outline}
                disabled={busy}
                testID="mannequinUploadPhotoBtn"
                onPress={onAnalyzePhoto}
              >
                <Ionicons name="image-outline" size={18} color="#173A55" />
                <Text style={s.label}>{t('mannequinTryOn.choosePhoto')}</Text>
              </Pressable>
            )}
            {onAnalyzeCamera && (
              <Pressable
                style={s.outline}
                disabled={busy}
                testID="mannequinTakePhotoBtn"
                onPress={onAnalyzeCamera}
              >
                <Ionicons name="camera-outline" size={18} color="#173A55" />
                <Text style={s.label}>{t('mannequinTryOn.camera')}</Text>
              </Pressable>
            )}
          </View>
          <Text style={s.privacy} testID="mannequinPrivacyNotice">
            {t('mannequinTryOn.privacyNotice')}
          </Text>
        </View>
      )}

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
      <Text style={s.help}>{t('mannequinTryOn.fit.staticRenderNote')}</Text>
    </View>
  );
}

const s = StyleSheet.create({
  panel: { gap: 10 },
  row: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' },
  models: { flexDirection: 'row', gap: 4, backgroundColor: '#EEF2F5', borderRadius: 22, padding: 3 },
  model: { paddingHorizontal: 16, paddingVertical: 10, borderRadius: 20 },
  white: { color: 'white' },
  label: { fontSize: 14, fontWeight: '600', color: '#152D40' },
  value: { fontSize: 13, color: '#47667B' },
  deriveCard: {
    backgroundColor: '#F5F7F9',
    borderRadius: 16,
    padding: 12,
    gap: 8,
    borderWidth: 1,
    borderColor: '#E5EBEF',
  },
  deriveTitle: { fontSize: 14, fontWeight: '700', color: '#152D40' },
  buttons: { flexDirection: 'row', gap: 10 },
  outline: {
    flex: 1,
    backgroundColor: '#FFF',
    borderRadius: 12,
    borderWidth: 1,
    borderColor: '#CED8E0',
    paddingVertical: 10,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 7,
  },
  privacy: { fontSize: 12, color: '#536878' },
  slider: { paddingHorizontal: 2 },
  track: {
    height: 34,
    marginHorizontal: 7,
    alignItems: 'center',
    flexDirection: 'row',
    justifyContent: 'space-between',
  },
  line: { position: 'absolute', backgroundColor: '#DCE3E7', height: 4, width: '100%', borderRadius: 4 },
  dot: { width: 10, height: 10, borderRadius: 5, backgroundColor: '#CBD6DE' },
  fill: { backgroundColor: '#1D4965' },
  thumb: {
    height: 22,
    width: 22,
    borderRadius: 12,
    marginHorizontal: -6,
    borderColor: 'white',
    borderWidth: 3,
    shadowColor: '#112D42',
    shadowOpacity: 0.2,
    shadowRadius: 4,
    elevation: 2,
  },
  help: { fontSize: 13, lineHeight: 18, color: '#536878' },
});
