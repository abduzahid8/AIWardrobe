import { isBodySpec3D } from '../../mannequin-stage1/bodySpec3d.js';

function codedError(message, statusCode, code) {
  const error = new Error(message);
  error.statusCode = statusCode;
  error.code = code;
  return error;
}

export function buildBodySpecProfileUpdate(existing, bodySpec, additionalUpdates = {}) {
  if (!isBodySpec3D(bodySpec)) {
    throw codedError('A valid 3d_v1 BodySpec3D is required', 400, 'INVALID_BODY_SPEC');
  }
  const updates = {
    ...additionalUpdates,
    mannequin_spec: bodySpec,
    body_type: bodySpec.bodyType,
    status: 'ready',
    privacy: {
      ...(existing?.privacy || {}),
      ...(additionalUpdates.privacy || {}),
      retainSourcePhoto: false,
    },
    version: Number(existing?.version || 1) + 1,
  };
  const suppliedHeight = bodySpec.estimatedMeasurementsCm.heightCm;
  if (Number.isFinite(suppliedHeight)) {
    updates.height_value_cm = suppliedHeight;
    updates.height_confidence = 'medium';
    updates.height_source = 'manual';
    updates.height_updated_at = bodySpec.derivedAt;
  }
  return updates;
}

export async function persistBodySpec3DToProfile(client, {
  userId,
  profileId,
  bodySpec,
  additionalUpdates = {},
}) {
  if (!client || !userId || !profileId) {
    throw codedError('Authenticated user and bodyProfileId are required', 400, 'INVALID_PROFILE_TARGET');
  }
  const { data: existing, error: fetchError } = await client
    .from('body_profiles')
    .select('*')
    .eq('id', profileId)
    .eq('user_id', userId)
    .maybeSingle();
  if (fetchError) throw fetchError;
  if (!existing) throw codedError('Body profile not found', 404, 'BODY_PROFILE_NOT_FOUND');

  const updates = buildBodySpecProfileUpdate(existing, bodySpec, additionalUpdates);
  const { data, error } = await client
    .from('body_profiles')
    .update(updates)
    .eq('id', profileId)
    .eq('user_id', userId)
    .select()
    .single();
  if (error) throw error;
  return data;
}
