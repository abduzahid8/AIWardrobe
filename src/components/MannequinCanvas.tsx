import React, { useEffect, useMemo, useRef, useState } from 'react';
import { ActivityIndicator, Animated, Pressable, StyleSheet, Text, View } from 'react-native';
import { ExpoImage as MediaImage } from './MediaImage';
import useAuthStore from '../../store/auth';
import { isTryOnResult, optionalViewUrls, resolveMannequin, viewUrls } from '../services/mannequinService';
import { bucketForFit, readFit, validSpec } from '../services/mannequinFit';
import type { BodySpec3D, MannequinViews } from '../types/mannequin';

const coreAngles = [
  ['frontUrl', 'Front'],
  ['left34Url', '3/4 L'],
  ['right34Url', '3/4 R'],
] as const;
const extraAngles = [
  ['sideUrl', 'Side'],
  ['backUrl', 'Back'],
] as const;
type Angle = keyof MannequinViews;
interface Props {
  mannequinSpec: BodySpec3D;
  compositeUri?: string | null;
  testID?: string;
  width?: number;
  height?: number;
  prefetchFit?: boolean;
}

function Pill({
  label,
  selected,
  onPress,
  id,
}: {
  label: string;
  selected: boolean;
  onPress: () => void;
  id: string;
}) {
  return (
    <Pressable
      accessibilityRole="button"
      accessibilityState={{ selected }}
      testID={id}
      onPress={onPress}
      style={[styles.pill, selected && styles.active]}
    >
      <Text style={[styles.label, selected && styles.selected]}>{label}</Text>
    </Pressable>
  );
}

export default function MannequinCanvas({
  mannequinSpec: spec,
  compositeUri,
  width = 264,
  height = 352,
  testID = 'mannequinCanvas',
  prefetchFit,
}: Props) {
  const session = useAuthStore((state) => state.session);
  const token = session?.access_token;
  const owner = session?.user.id;
  const id = validSpec(spec) ? spec.mannequinBucketId : '';
  const [angle, setAngle] = useState<Angle>('frontUrl');
  const [resolved, setResolved] = useState<{ owner: string; id: string; views: MannequinViews }>();
  const [retry, setRetry] = useState(0);
  const [failed, setFailed] = useState('');
  const [loaded, setLoaded] = useState('');
  const [dressed, setDressed] = useState(false);
  const [ready, setReady] = useState('');
  const fade = useRef(new Animated.Value(0)).current;
  const headers = useMemo(() => ({ Authorization: 'Bearer ' + token }), [token]);

  // The first JWT-authorized resolve validates the bank origin and URL layout.
  // Subsequent fit edits change only the canonical bucket segment. Every GET rechecks the JWT.
  const trusted = !!owner && resolved?.owner === owner;
  useEffect(() => {
    if (!owner || !id || trusted) return;
    let active = true;
    resolveMannequin(id)
      .then((views) => {
        if (active) setResolved({ owner, id, views });
      })
      .catch(() => {
        if (active) setFailed(id);
      });
    return () => {
      active = false;
    };
  }, [owner, id, trusted, retry]);

  const views = useMemo(() => {
    if (!trusted || !id) return undefined;
    if (resolved?.id === id) return resolved.views;
    const base = viewUrls(id);
    if (id.startsWith('m_') && (resolved?.views.sideUrl || resolved?.views.backUrl)) {
      const extras = optionalViewUrls(id);
      return {
        ...base,
        ...(resolved.views.sideUrl ? { sideUrl: extras.sideUrl } : {}),
        ...(resolved.views.backUrl ? { backUrl: extras.backUrl } : {}),
      };
    }
    return base;
  }, [trusted, id, resolved]);
  const availableAngles = useMemo(
    () => [
      ...coreAngles,
      ...extraAngles.filter(([key]) => Boolean(views?.[key])),
    ],
    [views]
  );
  const effectiveAngle: Angle = views?.[angle] ? angle : 'frontUrl';
  const bare = views?.[effectiveAngle];
  const result = compositeUri && token && trusted && isTryOnResult(compositeUri, id) ? compositeUri : '';
  useEffect(() => {
    if (result) setAngle('frontUrl');
    setDressed(!!result);
    setReady('');
    fade.setValue(0);
  }, [fade, result]);
  useEffect(() => {
    const transition = Animated.timing(fade, {
      toValue: dressed && !!result && ready === result ? 1 : 0,
      duration: 260,
      useNativeDriver: true,
    });
    transition.start();
    return () => transition.stop();
  }, [fade, dressed, ready, result]);

  useEffect(() => {
    if (!prefetchFit || !id || !trusted || !token || !bare || loaded !== bare) return;
    const timer = setTimeout(() => {
      const fit = readFit(id);
      const other = fit.genderModel === 'female' ? 'male' : 'female';
      const urls = [viewUrls(bucketForFit({ ...fit, genderModel: other })).frontUrl];
      for (const key of ['height', 'shoulders', 'taper', 'build'] as const) {
        for (const next of [fit[key] - 1, fit[key] + 1]) {
          if (next < 0 || next > (key === 'build' ? 3 : 2)) continue;
          const nextId = bucketForFit({ ...fit, [key]: next });
          const nextUrl =
            effectiveAngle === 'sideUrl' || effectiveAngle === 'backUrl'
              ? optionalViewUrls(nextId)[effectiveAngle]
              : viewUrls(nextId)[effectiveAngle];
          if (nextUrl) urls.push(nextUrl);
        }
      }
      void MediaImage.prefetch(urls, { headers, cachePolicy: 'memory' }).catch(() => undefined);
    }, 280);
    return () => clearTimeout(timer);
  }, [id, bare, loaded, trusted, prefetchFit, token, headers, effectiveAngle]);

  const error = !id || !token || failed === id || (!!bare && failed === bare);
  return (
    <View testID={testID} style={styles.wrap}>
      <View style={[styles.photo, { width, height }]}>
        {bare && token && !error && (
          <MediaImage
            key={bare + retry}
            testID="mannequinBare"
            source={{ uri: bare, headers }}
            style={StyleSheet.absoluteFill}
            contentFit="contain"
            cachePolicy="memory"
            transition={prefetchFit ? 0 : 100}
            onLoad={() => setLoaded(bare)}
            onError={() => setFailed(bare)}
          />
        )}
        {result && failed !== result && (
          <Animated.View pointerEvents="none" style={[StyleSheet.absoluteFill, { opacity: fade }]}>
            <MediaImage
              key={result}
              testID="mannequinDressed"
              source={{ uri: result, headers }}
              style={StyleSheet.absoluteFill}
              cachePolicy="none"
              contentFit="contain"
              onLoad={() => setReady(result)}
              onError={() => {
                setDressed(false);
                setFailed(result);
              }}
            />
          </Animated.View>
        )}
        {error ? (
          <Pressable
            testID="retryMannequin"
            onPress={() => {
              setFailed('');
              setResolved(undefined);
              setRetry((n) => n + 1);
            }}
          >
            <Text style={styles.hint}>
              {token ? 'Mannequin unavailable. Tap to retry.' : 'Sign in to view your mannequin.'}
            </Text>
          </Pressable>
        ) : (
          (!bare || loaded !== bare || (dressed && ready !== result)) && (
            <View style={styles.loading}>
              <ActivityIndicator color="#243D55" />
              <Text style={styles.hint}>
                {dressed && ready !== result ? 'Loading outfit…' : 'Loading 3D mannequin…'}
              </Text>
            </View>
          )
        )}
      </View>
      <View style={styles.row}>
        {availableAngles.map(([key, label]) => (
          <Pill
            key={key}
            id={'angle-' + key}
            label={label}
            selected={effectiveAngle === key}
            onPress={() => {
              setDressed(false);
              setAngle(key);
            }}
          />
        ))}
      </View>
      {!!result &&
        (failed === result ? (
          <Text style={styles.hint}>Outfit unavailable. Showing bare 3D.</Text>
        ) : (
          <View style={styles.row}>
            <Pill id="compareBare" label="Bare 3D" selected={!dressed} onPress={() => setDressed(false)} />
            <Pill
              id="compareDressed"
              label="Dressed"
              selected={dressed}
              onPress={() => {
                setAngle('frontUrl');
                setDressed(true);
              }}
            />
          </View>
        ))}
    </View>
  );
}

const styles = StyleSheet.create({
  wrap: { alignItems: 'center', gap: 8 },
  photo: {
    justifyContent: 'center',
    alignItems: 'center',
    borderRadius: 20,
    overflow: 'hidden',
    backgroundColor: '#F4F5F7',
  },
  row: {
    flexDirection: 'row',
    alignItems: 'center',
    padding: 3,
    borderRadius: 24,
    backgroundColor: '#EEF0F3',
  },
  pill: { paddingHorizontal: 15, minHeight: 36, justifyContent: 'center', borderRadius: 20 },
  active: { backgroundColor: '#122D44' },
  label: { fontSize: 13, color: '#33495C', fontWeight: '600' },
  selected: { color: '#FFFFFF' },
  loading: { backgroundColor: '#F2F3F4EC', padding: 12, borderRadius: 12, gap: 6 },
  hint: { color: '#374D63', fontSize: 13, textAlign: 'center' },
});
