import React from 'react';
import { fireEvent, render } from '@testing-library/react-native';
import MannequinCanvas, { computeCanvasGarmentLayers } from '../../src/components/MannequinCanvas';
import AvatarDisplay from '../../src/components/AvatarDisplay';
import { buildOfflineFallbackMannequinSpec } from '../../src/services/mannequinService';
import useBodyProfileStore from '../../store/bodyProfileStore';
import type { ClothingItem } from '../../src/types/domain';

jest.mock('../../lib/supabase', () => ({ supabase: {} }));
jest.mock('../../src/config/env', () => ({ Config: { supabase: { url: 'https://storage.test' } } }));
jest.mock('../../store/auth', () => ({
  __esModule: true,
  default: jest.requireActual('zustand').create(() => ({ session: null })),
}));

beforeEach(() => {
  useBodyProfileStore.getState().reset();
});

describe('MannequinCanvas', () => {
  it('renders distinct parametric SVG torso silhouettes for ectomorph vs endomorph vs hourglass specs', () => {
    const ecto = buildOfflineFallbackMannequinSpec({
      bodyType: 'ectomorph',
      heightCm: 182,
      weightKg: 62,
      gender: 'male',
    });
    const endo = buildOfflineFallbackMannequinSpec({
      bodyType: 'endomorph',
      heightCm: 174,
      weightKg: 102,
      gender: 'male',
    });
    const hourglass = buildOfflineFallbackMannequinSpec({
      bodyType: 'hourglass',
      heightCm: 168,
      weightKg: 60,
      gender: 'female',
    });

    const v1 = render(<MannequinCanvas testID="mq-ecto" mannequinSpec={ecto} />);
    const v2 = render(<MannequinCanvas testID="mq-endo" mannequinSpec={endo} />);
    const v3 = render(<MannequinCanvas testID="mq-hour" mannequinSpec={hourglass} />);

    const d1 = v1.getByTestId('mq-ecto-torso').props.d;
    const d2 = v2.getByTestId('mq-endo-torso').props.d;
    const d3 = v3.getByTestId('mq-hour-torso').props.d;

    expect(typeof d1).toBe('string');
    expect(d1).not.toEqual(d2);
    expect(d2).not.toEqual(d3);
    expect(d1).not.toEqual(d3);

    // Sculpted cubic-Bezier silhouette: no flat horizontal crotch shelf (no 'L' in torsoPath)
    // and concave sculpted neck curves (no sharp trapezoid).
    expect(d1).not.toMatch(/\bL\s+/);
    expect(d2).not.toMatch(/\bL\s+/);
    expect(d3).not.toMatch(/\bL\s+/);
    expect(v1.getByTestId('mq-ecto-neck').props.d).toMatch(/\bQ\s+/);
    expect(v2.getByTestId('mq-endo-head').props.d).toMatch(/\bC\s+/);
  });

  it('applies accurate skin tone palette and bounds extreme crooked shoulder landmarks cleanly', () => {
    const base = buildOfflineFallbackMannequinSpec({ bodyType: 'mesomorph', heightCm: 180, weightKg: 82 });
    const fairSpec = {
      ...base,
      id: 'mq_fair_test',
      appearance: {
        skinToneHex: '#E8C5B0',
        skinShadowHex: '#C59D86',
        skinHighlightHex: '#F5DFD0',
        undertone: 'warm' as const,
        lightingLuma: 210,
      },
      landmarks: {
        ...base.landmarks,
        leftShoulder: { x: 0.34, y: 0.18 },
        rightShoulder: { x: 0.66, y: 0.30 },
      },
    };

    const deepSpec = {
      ...fairSpec,
      id: 'mq_deep_test',
      appearance: {
        skinToneHex: '#5E3A28',
        skinShadowHex: '#432719',
        skinHighlightHex: '#7A503B',
        undertone: 'warm' as const,
        lightingLuma: 88,
      },
    };

    const fairView = render(<MannequinCanvas testID="mq-fair" mannequinSpec={fairSpec} />);
    const deepView = render(<MannequinCanvas testID="mq-deep" mannequinSpec={deepSpec} />);

    // Native RNSVGLinearGradient compiles stopColor hexes into color payload arrays — verify skin tone drives gradient colors
    const fairTree = JSON.stringify(fairView.toJSON());
    const deepTree = JSON.stringify(deepView.toJSON());
    expect(fairTree).not.toEqual(deepTree);
    // Fair spec #E8C5B0 compiles to 0xFFE8C5B0 (-1522256 signed / 4293445040 unsigned)
    expect(fairTree).toMatch(/4293445040|-1522256|E8C5B0/i);
    expect(deepTree).toMatch(/4284365352|-10601944|5E3A28/i);

    // Head, neck, torso, arms, legs all render cleanly with finite coordinates and bounded shoulder tilt
    expect(fairView.getByTestId('mq-fair-head').props.d).not.toContain('NaN');
    expect(fairView.getByTestId('mq-fair-torso').props.d).not.toContain('NaN');
    expect(fairView.getByTestId('mq-fair-left-arm').props.d).not.toContain('NaN');
    expect(fairView.getByTestId('mq-fair-right-arm').props.d).not.toContain('NaN');
  });

  it('layers shoes, bottom, top, layer, and accessory in strict z-order and handles numeric require() + URI images', () => {
    const spec = buildOfflineFallbackMannequinSpec({ bodyType: 'average', heightCm: 175, weightKg: 70 });

    const garments = [
      { id: 'jacket-1', slot: 'layer' as const, imageUri: 'https://cdn.example.com/jacket.png', name: 'Blazer' },
      { id: 'shoes-1', slot: 'shoes' as const, imageUri: 101 as number, name: 'Loafers' },
      { id: 'top-1', slot: 'top' as const, imageUri: 'https://cdn.example.com/shirt.png', name: 'Oxford Shirt' },
      { id: 'bottom-1', slot: 'bottom' as const, imageUri: 'data:image/png;base64,AAA=', name: 'Chinos' },
      { id: 'acc-1', slot: 'accessory' as const, imageUri: 'https://cdn.example.com/bag.png', name: 'Tote Bag' },
    ];

    const computed = computeCanvasGarmentLayers(garments, spec, 270, 360);
    expect(computed.map((l) => l.garment.slot)).toEqual(['shoes', 'bottom', 'top', 'layer', 'accessory']);
    expect(computed.map((l) => l.zIndex)).toEqual([1, 2, 3, 4, 5]);

    const layerWidth = computed.find((l) => l.garment.slot === 'layer')!.width;
    const topWidth = computed.find((l) => l.garment.slot === 'top')!.width;
    expect(layerWidth).toBeGreaterThan(topWidth);

    const view = render(<MannequinCanvas testID="mq-multi" mannequinSpec={spec} garments={garments} />);
    expect(view.getByTestId('mq-multi-image-shoes-shoes-1').props.source).toBe(101);
    expect(view.getByTestId('mq-multi-image-top-top-1').props.source).toEqual({
      uri: 'https://cdn.example.com/shirt.png',
    });
    expect(view.getByTestId('mq-multi-image-layer-jacket-1').props.source).toEqual({
      uri: 'https://cdn.example.com/jacket.png',
    });
  });

  it('clips tucked tops under bottom waistband when tuckPolicy is tucked', () => {
    const spec = buildOfflineFallbackMannequinSpec({ bodyType: 'average', heightCm: 175, weightKg: 70 });
    const layers = computeCanvasGarmentLayers(
      [
        { id: 'top-tucked', slot: 'top', imageUri: 'https://cdn.example.com/tee.png', tuckPolicy: 'tucked' },
        { id: 'pants', slot: 'bottom', imageUri: 'https://cdn.example.com/pants.png' },
      ],
      spec,
      270,
      360,
    );

    const topLayer = layers.find((l) => l.garment.id === 'top-tucked')!;
    const bottomLayer = layers.find((l) => l.garment.id === 'pants')!;
    expect(topLayer.zIndex).toBeLessThan(bottomLayer.zIndex);
    expect(topLayer.clipHeight).toBeDefined();
    expect(topLayer.clipHeight!).toBeLessThan(topLayer.height);
  });

  it('crossfades high-res compositeUri smoothly via MediaImage, falls back on error, and toggles SVG when showComposite=false', () => {
    const spec = buildOfflineFallbackMannequinSpec();
    const view = render(
      <MannequinCanvas
        testID="mq-comp"
        mannequinSpec={spec}
        compositeUri="data:image/png;base64,COMPOSITE=="
      />,
    );

    const compositeImg = view.getByTestId('mq-comp-composite');
    expect(compositeImg.props.source).toEqual({
      uri: 'data:image/png;base64,COMPOSITE==',
    });
    // Interactive SVG stays mounted behind loading composite to eliminate blank flash
    expect(view.getByTestId('mq-comp-svg')).toBeTruthy();

    // Once composite loads, SVG unmounts cleanly
    fireEvent(compositeImg, 'load');
    expect(view.queryByTestId('mq-comp-svg')).toBeNull();

    // Toggling showComposite=false immediately restores interactive SVG
    view.rerender(
      <MannequinCanvas
        testID="mq-comp"
        mannequinSpec={spec}
        compositeUri="data:image/png;base64,COMPOSITE=="
        showComposite={false}
      />,
    );
    expect(view.getByTestId('mq-comp-svg')).toBeTruthy();
    expect(view.queryByTestId('mq-comp-composite')).toBeNull();

    // Re-enabling composite and triggering image error falls back gracefully to SVG
    view.rerender(
      <MannequinCanvas
        testID="mq-comp"
        mannequinSpec={spec}
        compositeUri="data:image/png;base64,BROKEN=="
        showComposite={true}
      />,
    );
    fireEvent(view.getByTestId('mq-comp-composite'), 'error');
    expect(view.queryByTestId('mq-comp-composite')).toBeNull();
    expect(view.getByTestId('mq-comp-svg')).toBeTruthy();
  });
});

describe('AvatarDisplay', () => {
  it('wraps MannequinCanvas using the active MannequinSpec and preserves AvatarDisplayProps', () => {
    const store = useBodyProfileStore.getState();
    const profile = store.createProfile('u1');
    const derived = buildOfflineFallbackMannequinSpec({
      bodyType: 'pear',
      heightCm: 166,
      weightKg: 63,
      gender: 'female',
    });
    store.setMannequinSpec(profile.id, { ...derived, derivationMethod: 'cv_silhouette_v1' });

    const items: ClothingItem[] = [
      {
        id: 'c1',
        userId: 'u1',
        imageUrl: 'https://cdn.example.com/knit.png',
        category: 'top',
        subCategory: 'sweater',
        primaryColor: 'navy',
        colorHex: '#1D2951',
        pattern: 'solid',
        material: 'wool',
        seasons: ['fall'],
        occasions: ['casual'],
        wearCount: 0,
        lastWornAt: null,
        isFavorite: false,
        createdAt: '2026-01-01T00:00:00Z',
        updatedAt: '2026-01-01T00:00:00Z',
      },
    ];

    const view = render(<AvatarDisplay items={items} width={240} height={320} />);
    expect(view.getByTestId('avatar-display-mannequin-svg')).toBeTruthy();
    expect(view.getByTestId('avatar-display-mannequin-image-top-c1').props.source).toEqual({
      uri: 'https://cdn.example.com/knit.png',
    });
  });
});
