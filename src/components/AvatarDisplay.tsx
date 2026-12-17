import React from 'react';
import { Dimensions } from 'react-native';
import useAuthStore from '../../store/auth';
import { useBodyProfileStore, selectActiveProfile } from '../../store/bodyProfileStore';
import { manualSpec, validSpec } from '../services/mannequinFit';
import type { ClothingItem } from '../types/domain';
import MannequinCanvas from './MannequinCanvas';

const { width: SCREEN_WIDTH } = Dimensions.get('window');

const AVATAR_WIDTH = Math.min(SCREEN_WIDTH * 0.65, 280);
const AVATAR_HEIGHT = Math.round(AVATAR_WIDTH * (4 / 3));

export interface AvatarDisplayProps {
  /** Legacy props. Clothing is visible only in a verified dressed result. */
  items: ClothingItem[];
  /** Optional user face photo URI (retained for backward compatibility) */
  facePhotoUri?: string;
  /** Dimensions to render the avatar at */
  width?: number;
  height?: number;
  /** Optional pre-rendered high-res composite URI */
  compositeUri?: string | null;
}

export default function AvatarDisplay({
  width = AVATAR_WIDTH,
  height = AVATAR_HEIGHT,
  compositeUri,
}: AvatarDisplayProps) {
  const owner = useAuthStore((state) => state.session?.user.id);
  const active = useBodyProfileStore(selectActiveProfile);
  const spec = owner && owner === active?.userId ? active.mannequinSpec : undefined;
  return (
    <MannequinCanvas
      testID="avatar-display-mannequin"
      mannequinSpec={validSpec(spec) ? spec : manualSpec()}
      compositeUri={compositeUri}
      width={width}
      height={height}
    />
  );
}
