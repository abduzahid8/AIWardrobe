import React, { useRef } from 'react';
import { Pressable, StyleSheet, Text, View } from 'react-native';
import { adjustFit, readFit, type Fit } from '../services/mannequinFit';
import type { BodySpec3D } from '../types/mannequin';

const fields = [
  ['height', 'Height', ['Shorter', 'Medium', 'Taller']],
  ['shoulders', 'Shoulder-to-hip', ['Narrow', 'Balanced', 'Broad']],
  ['taper', 'Waist taper', ['Straight', 'Medium', 'Defined']],
  ['build', 'Build / mass', ['Light', 'Medium', 'Athletic', 'Full']],
] as const;

function Slider({
  field,
  value,
  set,
}: {
  field: (typeof fields)[number];
  value: number;
  set: (n: number) => void;
}) {
  const [key, title, labels] = field;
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
        <Text style={s.value}>{labels[value]}</Text>
      </View>
      <View
        accessible
        accessibilityRole="adjustable"
        accessibilityLabel={title}
        accessibilityValue={{ min: 0, max, now: value, text: labels[value] }}
        accessibilityActions={[{ name: 'increment' }, { name: 'decrement' }]}
        onAccessibilityAction={(e) =>
          set(Math.max(0, Math.min(max, value + (e.nativeEvent.actionName === 'increment' ? 1 : -1))))
        }
        testID={'fit-' + key}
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
            key={label}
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
}: {
  spec: BodySpec3D;
  onChange: (next: BodySpec3D) => void;
}) {
  const fit = readFit(spec.mannequinBucketId);
  function change(patch: Partial<Fit>) {
    const next = adjustFit(spec, patch);
    if (next !== spec) onChange(next);
  }
  return (
    <View style={s.panel}>
      <View style={s.row}>
        <Text style={s.label}>Studio model</Text>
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
                {model === 'male' ? 'Male' : 'Female'}
              </Text>
            </Pressable>
          ))}
        </View>
      </View>
      {fields.map((field) => (
        <Slider key={field[0]} field={field} value={fit[field[0]]} set={(n) => change({ [field[0]]: n })} />
      ))}
      <Text style={s.help}>
        Adjust the silhouette if loose clothing changed the estimate. Your measurements stay the same.
      </Text>
    </View>
  );
}

const s = StyleSheet.create({
  panel: { gap: 8 },
  row: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' },
  models: { flexDirection: 'row', gap: 4, backgroundColor: '#EEF2F5', borderRadius: 22, padding: 3 },
  model: { paddingHorizontal: 16, paddingVertical: 10, borderRadius: 20 },
  white: { color: 'white' },
  label: { fontSize: 14, fontWeight: '600', color: '#152D40' },
  value: { fontSize: 13, color: '#47667B' },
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
