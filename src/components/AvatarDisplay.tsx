/**
 * src/components/AvatarDisplay.tsx — Layered avatar + clothing compositor
 *
 * Preserves the legacy `AvatarDisplayProps` contract while delegating rendering
 * to the parametric `MannequinCanvas` powered by the user's active `MannequinSpec`
 * (or a deterministic `BodyProfile`-parameterized fallback when no photo has been
 * derived yet).
 */

import React, { useMemo } from 'react';
import { Dimensions } from 'react-native';
import { useBodyProfileStore, selectActiveProfile } from '../../store/bodyProfileStore';
import {
  buildOfflineFallbackMannequinSpec,
  mapCategoryToTryOnSlot,
} from '../services/mannequinService';
import type { ClothingItem } from '../types/domain';
import MannequinCanvas, { type MannequinCanvasGarment } from './MannequinCanvas';

const { width: SCREEN_WIDTH } = Dimensions.get('window');

const AVATAR_WIDTH = Math.min(SCREEN_WIDTH * 0.65, 280);
const AVATAR_HEIGHT = Math.round(AVATAR_WIDTH * (4 / 3));

export interface AvatarDisplayProps {
  /** List of clothing items to overlay on the avatar */
  items: ClothingItem[];
  /** Optional user face photo URI (retained for backward compatibility) */
  facePhotoUri?: string;
  /** Dimensions to render the avatar at */
  width?: number;
  height?: number;
  /** Optional pre-rendered high-res composite URI */
  compositeUri?: string | null;
}

const AvatarDisplay = ({
  items,
  width = AVATAR_WIDTH,
  height = AVATAR_HEIGHT,
  compositeUri,
}: AvatarDisplayProps) => {
  const activeProfile = useBodyProfileStore(selectActiveProfile);

  const mannequinSpec = useMemo(() => {
    if (activeProfile?.mannequinSpec) {
      return activeProfile.mannequinSpec;
    }
    return buildOfflineFallbackMannequinSpec({ profile: activeProfile });
  }, [activeProfile]);

  const garments = useMemo<MannequinCanvasGarment[]>(() => {
    if (!Array.isArray(items)) return [];
    return items.map((item) => ({
      id: item.id,
      name: item.name || item.subCategory || item.category,
      slot: mapCategoryToTryOnSlot(item.category, item.subCategory, item.name),
      imageUri: item.thumbnailUrl || item.imageUrl || undefined,
      category: item.category,
      subCategory: item.subCategory,
    }));
  }, [items]);

  return (
    <MannequinCanvas
      testID="avatar-display-mannequin"
      mannequinSpec={mannequinSpec}
      garments={garments}
      compositeUri={compositeUri}
      width={width}
      height={height}
      emptyLabel="Tap items below to try on"
    />
  );
};

export default AvatarDisplay;
