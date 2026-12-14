import { supabase } from '../../lib/supabase';
import type { ClothingItem } from '../types/domain';
import { authEvents } from '../../store/authEvents';

function generateVersionedObjectId(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  return 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, (c) => {
    const r = (Math.random() * 16) | 0;
    const v = c === 'x' ? r : (r & 0x3) | 0x8;
    return v.toString(16);
  });
}

/** The editor persists directly to the same owner-protected table as wardrobe uploads. */
export async function saveClothingEdits(id: string, updates: Partial<ClothingItem>): Promise<{ id: string }> {
  const revision = authEvents.getRevision();
  const { data: sessionData, error: sessionError } = await supabase.auth.getSession();
  const owner = sessionData.session?.user.id;
  if (sessionError || !owner || revision !== authEvents.getRevision()) throw new Error('Signed-in account required');
  const fields: Record<string, unknown> = { updated_at: new Date().toISOString() };
  if (updates.category !== undefined) fields.category = updates.category;
  if (updates.subCategory !== undefined) { fields.sub_category = updates.subCategory; fields.type = updates.subCategory; }
  if (updates.primaryColor !== undefined) fields.primary_color = updates.primaryColor;
  if (updates.colorHex !== undefined) fields.color_hex = updates.colorHex;
  if (updates.seasons !== undefined) fields.seasons = updates.seasons;
  if (updates.occasions !== undefined) fields.occasions = updates.occasions;
  const { data, error } = await supabase.from('clothing_items').update(fields)
    .eq('id', id).eq('user_id', owner).select('id').single();
  if (error) throw error;
  if (revision !== authEvents.getRevision()) throw new Error('Account changed during save');
  if (data?.id !== id) throw new Error('Item save was not confirmed');
  return { id: data.id };
}

/**
 * Stages full-res image + 512px thumbnail (when native), uploads to a NEW
 * versioned objectId so MediaImage/ExpoImage cacheKey automatically cache-busts,
 * updates clothing_items.image_url and thumbnail_url under auth revision guards,
 * and cleans up temporary staged pending media.
 */
export async function saveClothingMediaUpdate(
  id: string,
  imageUri: string,
): Promise<{ id: string; imageUrl: string; thumbnailUrl: string }> {
  if (!id?.trim() || !imageUri?.trim()) {
    throw new Error('Invalid clothing media update');
  }
  const revision = authEvents.getRevision();
  const { data: sessionData, error: sessionError } = await supabase.auth.getSession();
  const owner = sessionData.session?.user.id;
  if (sessionError || !owner || revision !== authEvents.getRevision() || !authEvents.canApplyToUser(owner)) {
    throw new Error('Signed-in account required');
  }
  const ensureSameAccount = () => {
    if (revision !== authEvents.getRevision() || !authEvents.canApplyToUser(owner)) {
      throw new Error('Account changed during save');
    }
  };

  // Lazy-load media & platform modules so lightweight metadata editor imports do
  // not eagerly initialize native image codecs.
  // eslint-disable-next-line @typescript-eslint/no-var-requires
  const { Platform } = require('react-native') as typeof import('react-native');
  // eslint-disable-next-line @typescript-eslint/no-var-requires
  const { uploadWardrobeImage, wardrobeMediaReference, WardrobeMediaError } = require('./wardrobeMedia') as typeof import('./wardrobeMedia');
  // eslint-disable-next-line @typescript-eslint/no-var-requires
  const { stageNativeWardrobeImage, removePendingWardrobeImage } = require('./pendingWardrobeMedia') as typeof import('./pendingWardrobeMedia');

  const existingCloud = wardrobeMediaReference(imageUri);
  if (existingCloud && existingCloud.owner !== owner) {
    throw new WardrobeMediaError('access_denied');
  }

  const versionedObjectId = generateVersionedObjectId();
  const needsNativeStaging = Platform.OS !== 'web' && !/^https?:\/\//i.test(imageUri);
  const stagedUris: string[] = [];

  try {
    let originalSource = imageUri;
    let thumbnailSource = imageUri;

    if (needsNativeStaging) {
      const stagedOriginal = await stageNativeWardrobeImage(owner, generateVersionedObjectId(), imageUri);
      stagedUris.push(stagedOriginal);
      ensureSameAccount();

      // eslint-disable-next-line @typescript-eslint/no-var-requires
      const { createNativeWardrobeThumbnail } = require('./wardrobeThumbnail') as typeof import('./wardrobeThumbnail');
      const stagedThumbnail = await createNativeWardrobeThumbnail(owner, generateVersionedObjectId(), stagedOriginal);
      stagedUris.push(stagedThumbnail);
      ensureSameAccount();

      originalSource = stagedOriginal;
      thumbnailSource = stagedThumbnail;
    }

    const [imageUrl, thumbnailUrl] = originalSource === thumbnailSource
      ? await uploadWardrobeImage(owner, versionedObjectId, originalSource, undefined, 'original').then((url) => [url, url] as const)
      : await Promise.all([
          uploadWardrobeImage(owner, versionedObjectId, originalSource, undefined, 'original'),
          uploadWardrobeImage(owner, versionedObjectId, thumbnailSource, undefined, 'thumbnail'),
        ]);

    ensureSameAccount();

    const { data, error } = await supabase
      .from('clothing_items')
      .update({
        image_url: imageUrl,
        thumbnail_url: thumbnailUrl,
        updated_at: new Date().toISOString(),
      })
      .eq('id', id)
      .eq('user_id', owner)
      .select('id')
      .single();

    if (error) throw error;
    ensureSameAccount();
    if (data?.id !== id) throw new Error('Item save was not confirmed');

    return { id: data.id, imageUrl, thumbnailUrl };
  } finally {
    if (stagedUris.length > 0) {
      await Promise.allSettled(stagedUris.map((uri) => removePendingWardrobeImage(owner, uri)));
    }
  }
}

/** Idempotent owner-scoped removal: an already absent owner row is complete. */
export async function deleteClothingItem(id: string): Promise<void> {
  const revision = authEvents.getRevision();
  const { data, error: sessionError } = await supabase.auth.getSession();
  const owner = data.session?.user.id;
  if (sessionError || !owner || revision !== authEvents.getRevision()) throw new Error('Signed-in account required');
  const { error } = await supabase.from('clothing_items').delete().eq('id', id).eq('user_id', owner);
  if (error) throw error;
  if (revision !== authEvents.getRevision()) throw new Error('Account changed during removal');
}
