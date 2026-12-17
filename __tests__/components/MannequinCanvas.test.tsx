import React from 'react';
import { fireEvent, render, waitFor } from '@testing-library/react-native';
import MannequinCanvas from '../../src/components/MannequinCanvas';
import AvatarDisplay from '../../src/components/AvatarDisplay';
import { manualSpec, adjustFit } from '../../src/services/mannequinFit';
import { resolveMannequin, viewUrls } from '../../src/services/mannequinService';

jest.mock('../../store/auth', () => ({
  __esModule: true,
  default: jest.requireActual('zustand').create(() => ({
    session: { user: { id: 'user-1' }, access_token: 'test-token' },
  })),
}));
jest.mock('../../src/components/MediaImage', () => ({ ExpoImage: jest.requireActual('react-native').Image }));
jest.mock('../../src/config/env', () => ({
  __esModule: true,
  default: { api: { tryonWorkerUrl: 'https://worker.test' } },
}));
jest.mock('../../src/services/mannequinService', () => ({
  ...jest.requireActual('../../src/services/mannequinService'),
  resolveMannequin: jest.fn(),
}));
const spec = manualSpec();
const url =
  'https://worker.test/v1/tryon/results/private/' + spec.mannequinBucketId + '/' + 'b'.repeat(64) + '.webp';
beforeEach(() => {
  jest.clearAllMocks();
  (resolveMannequin as jest.Mock).mockImplementation(async (id: string) => viewUrls(id));
});

it('uses authenticated studio views and switches both angles', async () => {
  const ui = render(<MannequinCanvas mannequinSpec={spec} />);
  const bare = await ui.findByTestId('mannequinBare');
  expect(bare.props.source.headers.Authorization).toBe('Bearer test-token');
  expect(bare.props.source.uri).toContain('/front_rgb.png');
  for (const angle of ['left34', 'right34', 'front']) {
    fireEvent.press(ui.getByTestId('angle-' + angle + 'Url'));
    expect(ui.getByTestId('mannequinBare').props.source.uri).toContain('/' + angle + '_rgb.png');
  }
});

it('compares only the front and invalidates stale dressed views on a bucket change without another resolve', async () => {
  const ui = render(<MannequinCanvas mannequinSpec={spec} compositeUri={url} />);
  fireEvent(await ui.findByTestId('mannequinDressed'), 'load');
  fireEvent.press(ui.getByTestId('compareBare'));
  expect(ui.getByTestId('compareBare').props.accessibilityState.selected).toBe(true);
  expect(ui.queryByTestId('angle-left34Url')).toBeNull();
  fireEvent.press(ui.getByTestId('compareDressed'));
  expect(ui.getByTestId('compareDressed').props.accessibilityState.selected).toBe(true);
  ui.rerender(<MannequinCanvas mannequinSpec={adjustFit(spec, { build: 3 })} compositeUri={url} />);
  expect(ui.queryByTestId('mannequinDressed')).toBeNull();
  expect(ui.getByTestId('mannequinBare').props.source.uri).toContain('_b3/');
  expect(resolveMannequin).toHaveBeenCalledTimes(1);
});

it('never sends bearer credentials to a supplied result host', async () => {
  const ui = render(
    <MannequinCanvas mannequinSpec={spec} compositeUri={url.replace('worker.test', 'unsafe.example')} />
  );
  await ui.findByTestId('mannequinBare');
  expect(ui.queryByTestId('mannequinDressed')).toBeNull();
});

it('shows the bare model if a dressed image fails', async () => {
  const ui = render(<MannequinCanvas mannequinSpec={spec} compositeUri={url} />);
  fireEvent(await ui.findByTestId('mannequinDressed'), 'error');
  expect(ui.queryByTestId('mannequinDressed')).toBeNull();
  expect(ui.getByText(/resultUnavailable|Outfit unavailable/)).toBeTruthy();
});

it('allows a failed resolve to be retried through AvatarDisplay', async () => {
  (resolveMannequin as jest.Mock).mockRejectedValueOnce(new Error('missing'));
  const ui = render(<AvatarDisplay items={[]} />);
  fireEvent.press(await ui.findByTestId('retryMannequin'));
  await waitFor(() => expect(ui.getByTestId('mannequinBare')).toBeTruthy());
});

it('opens and closes the full-screen pinch-to-zoom modal from the dressed mannequin and expand button', async () => {
  const ui = render(<MannequinCanvas mannequinSpec={spec} compositeUri={url} />);
  expect(ui.queryByTestId('expandZoomBtn')).toBeNull();
  fireEvent(await ui.findByTestId('mannequinDressed'), 'load');

  expect(ui.getByTestId('expandZoomBtn')).toBeTruthy();
  fireEvent.press(ui.getByTestId('mannequinZoomTrigger'));

  const scroll = ui.getByTestId('zoomScrollView');
  expect(scroll.props.maximumZoomScale).toBe(3);
  expect(scroll.props.minimumZoomScale).toBe(1);
  expect(scroll.props.centerContent).toBe(true);
  expect(scroll.props.showsHorizontalScrollIndicator).toBe(false);
  expect(scroll.props.showsVerticalScrollIndicator).toBe(false);
  expect(ui.getByTestId('zoomedMannequinImage').props.source.uri).toBe(url);

  fireEvent.press(ui.getByTestId('closeZoomModalBtn'));
  expect(ui.queryByTestId('mannequinZoomModal')).toBeNull();

  fireEvent.press(ui.getByTestId('expandZoomBtn'));
  expect(ui.getByTestId('mannequinZoomModal')).toBeTruthy();
  fireEvent.press(ui.getByTestId('closeZoomModalBtn'));
  expect(ui.queryByTestId('mannequinZoomModal')).toBeNull();
});
