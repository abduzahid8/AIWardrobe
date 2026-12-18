import React from 'react';
import { Alert } from 'react-native';
import { render, fireEvent, waitFor, act } from '@testing-library/react-native';

import BodyProfileScreen from '../../screens/BodyProfileScreen';
import useBodyProfileStore, { selectActiveProfile } from '../../store/bodyProfileStore';
import { manualSpec } from '../../src/services/mannequinFit';
import { syncProfile } from '../../src/services/mannequinProfile';

const mockNavigate = jest.fn();
const mockGoBack = jest.fn();

jest.mock('../../src/config/env', () => {
  const Config = {
    supabase: { url: 'https://test.supabase.co', anonKey: 'test-key' },
    api: { url: 'http://localhost:3000', tryonWorkerUrl: 'https://worker.test' },
  };
  return { __esModule: true, Config, default: Config };
});

jest.mock('@react-navigation/native', () => {
  const actual = jest.requireActual('@react-navigation/native');
  return {
    ...actual,
    useNavigation: () => ({ navigate: mockNavigate, goBack: mockGoBack, canGoBack: () => true }),
  };
});

jest.mock('react-i18next', () => {
  const enLocale = require('../../i18n/locales/en.json') as Record<string, unknown>;
  const lookup = (pathKey: string): unknown => {
    const parts = pathKey.split('.');
    let cur: unknown = enLocale;
    for (const part of parts) {
      if (cur && typeof cur === 'object' && part in (cur as Record<string, unknown>)) {
        cur = (cur as Record<string, unknown>)[part];
      } else {
        return undefined;
      }
    }
    return cur;
  };
  return {
    useTranslation: () => ({
      t: (
        key: string,
        opts?: string | { defaultValue?: string; returnObjects?: boolean; [k: string]: unknown }
      ) => {
        const val = lookup(key);
        if (typeof opts === 'string') return typeof val === 'string' ? val : opts;
        if (opts?.returnObjects && Array.isArray(val)) return val;
        let text = typeof val === 'string' ? val : opts?.defaultValue || key;
        if (opts && typeof opts === 'object') {
          for (const [k, v] of Object.entries(opts)) {
            if (k !== 'defaultValue' && k !== 'returnObjects') {
              text = text.replace(new RegExp(`\\{\\{${k}\\}\\}`, 'g'), String(v));
            }
          }
        }
        return text;
      },
    }),
  };
});

jest.mock('expo-haptics', () => ({
  selectionAsync: jest.fn().mockResolvedValue(undefined),
  notificationAsync: jest.fn().mockResolvedValue(undefined),
}));

jest.mock('../../store/auth', () => ({
  __esModule: true,
  default: jest.requireActual('zustand').create(() => ({
    user: { id: 'user-body-1' },
    session: { user: { id: 'user-body-1' }, access_token: 'test-token' },
  })),
}));

jest.mock('../../src/components/MediaImage', () => ({
  Image: jest.requireActual('react-native').Image,
  ExpoImage: jest.requireActual('react-native').Image,
}));

jest.mock('../../src/services/mannequinService', () => {
  const actual = jest.requireActual('../../src/services/mannequinService');
  return {
    ...actual,
    resolveMannequin: jest.fn(async (id: string) => actual.viewUrls(id)),
  };
});

jest.mock('../../src/services/mannequinProfile', () => ({
  syncProfile: jest.fn().mockResolvedValue('synced'),
  restoreMannequin: jest.fn().mockResolvedValue(undefined),
}));

describe('BodyProfileScreen', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    useBodyProfileStore.setState({ profiles: {}, activeProfileId: null });
    jest.spyOn(Alert, 'alert').mockImplementation(() => undefined);
  });

  afterEach(() => {
    jest.restoreAllMocks();
  });

  it('omits legacy English debug text and Studio preview copy', async () => {
    const state = useBodyProfileStore.getState();
    const profile = state.createProfile('user-body-1');
    state.setMannequinSpec(profile.id, {
      ...manualSpec('male', 'average', 175),
      source: 'sam_3d_body_modal',
      unknowns: ['lower body occluded'],
    });

    const ui = render(<BodyProfileScreen />);
    await ui.findByTestId('mannequinBare');

    expect(ui.queryByText(/Photo estimate/i)).toBeNull();
    expect(ui.queryByText(/Studio preview/i)).toBeNull();
    expect(ui.queryByText(/Relative mass index/i)).toBeNull();
    expect(ui.queryByText(/Your source photo is discarded/i)).toBeNull();
    expect(ui.queryByText(/lower body occluded/i)).toBeNull();
  });

  it('morphs mannequin bucket live on silhouette preset tap, height input, and MannequinFitControls', async () => {
    const state = useBodyProfileStore.getState();
    const profile = state.createProfile('user-body-1');
    state.setHeight(profile.id, 175, 'manual');
    state.setMannequinSpec(profile.id, manualSpec('male', 'average', 175));

    const ui = render(<BodyProfileScreen />);
    await ui.findByTestId('mannequinBare');
    expect(ui.getByTestId('mannequinBare').props.source.uri).toContain('m_h1_sh1_wt1_b1');

    // Tap Athletic (mesomorph) preset
    fireEvent.press(ui.getByTestId('bodyTypePreset-mesomorph'));
    await waitFor(() =>
      expect(ui.getByTestId('mannequinBare').props.source.uri).toContain('m_h1_sh2_wt1_b2')
    );

    // Type height 192 -> _h2_
    fireEvent.changeText(ui.getByTestId('bodyProfileHeight'), '192');
    await waitFor(() =>
      expect(ui.getByTestId('mannequinBare').props.source.uri).toContain('_h2_')
    );

    // Adjust MannequinFitControls build slider via accessibility action increment (b2 -> b3)
    const buildSlider = ui.getByTestId('fit-build');
    fireEvent(buildSlider, 'accessibilityAction', { nativeEvent: { actionName: 'increment' } });
    await waitFor(() =>
      expect(ui.getByTestId('mannequinBare').props.source.uri).toContain('_b3/')
    );
  });

  it('keeps Exact measurements accordion collapsed by default and expands on toggle', async () => {
    const state = useBodyProfileStore.getState();
    const profile = state.createProfile('user-body-1');
    state.setMannequinSpec(profile.id, manualSpec('male', 'average', 175));

    const ui = render(<BodyProfileScreen />);
    await ui.findByTestId('bodyProfileMoreToggle');

    expect(ui.queryByTestId('bodyProfileMoreContent')).toBeNull();
    fireEvent.press(ui.getByTestId('bodyProfileMoreToggle'));
    expect(ui.getByTestId('bodyProfileMoreContent')).toBeTruthy();
  });

  it('saves previewSpec, retainSourcePhoto: false, and calls syncProfile on bodyProfileSave', async () => {
    const state = useBodyProfileStore.getState();
    const profile = state.createProfile('user-body-1');
    state.setHeight(profile.id, 175, 'manual');
    state.setWeight(profile.id, 72);
    state.setMannequinSpec(profile.id, manualSpec('male', 'average', 175));

    const ui = render(<BodyProfileScreen />);
    await ui.findByTestId('bodyProfileSave');

    fireEvent.changeText(ui.getByTestId('bodyProfileHeight'), '192');
    fireEvent.press(ui.getByTestId('bodyTypePreset-endomorph'));

    await act(async () => {
      fireEvent.press(ui.getByTestId('bodyProfileSave'));
    });

    await waitFor(() => expect(syncProfile).toHaveBeenCalledWith(profile.id, true));

    const saved = selectActiveProfile(useBodyProfileStore.getState());
    expect(saved?.privacy.retainSourcePhoto).toBe(false);
    expect(saved?.mannequinSpec?.mannequinBucketId).toContain('_h2_');
    expect(saved?.mannequinSpec?.mannequinBucketId).toContain('_b3');
  });

  it('persists modified previewSpec and navigates to MannequinTryOn on bodyProfileTryOnBtn', async () => {
    const state = useBodyProfileStore.getState();
    const profile = state.createProfile('user-body-1');
    state.setHeight(profile.id, 175, 'manual');
    state.setMannequinSpec(profile.id, manualSpec('male', 'average', 175));

    const ui = render(<BodyProfileScreen />);
    await ui.findByTestId('bodyProfileTryOnBtn');

    fireEvent.press(ui.getByTestId('bodyTypePreset-ectomorph'));
    fireEvent.press(ui.getByTestId('bodyProfileTryOnBtn'));

    const saved = selectActiveProfile(useBodyProfileStore.getState());
    expect(saved?.mannequinSpec?.mannequinBucketId).toContain('_b0');
    expect(mockNavigate).toHaveBeenCalledWith('MannequinTryOn', {
      sourceScreen: 'BodyProfile',
    });
  });
});
