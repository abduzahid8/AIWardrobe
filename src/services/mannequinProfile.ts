import { supabase } from '../../lib/supabase';
import useBodyProfileStore from '../../store/bodyProfileStore';
import { coerceMaleSpec, validSpec } from './mannequinFit';
import type { BodySpec3D } from '../types/mannequin';

const uuid = /^[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$/i;
type Saved = 'synced' | 'needsHeight' | 'local';

// Serialize writes so a slow response can never overwrite a more recent drag.
let lastWrite: Promise<Saved> = Promise.resolve('local');
export function syncProfile(id: string, withMeasurements = false): Promise<Saved> {
  lastWrite = lastWrite.then(() => save(id, withMeasurements)).catch(() => 'local' as const);
  return lastWrite;
}

async function save(id: string, withMeasurements: boolean): Promise<Saved> {
  const state = useBodyProfileStore.getState();
  const profile = state.profiles[id];
  const userId = (await supabase.auth.getSession()).data.session?.user.id;
  if (!userId || profile?.userId !== userId || state.activeProfileId !== id) return 'local';
  const remoteId = profile.remoteId || (uuid.test(id) ? id : null);
  const query = supabase.from('body_profiles').select('*').eq('user_id', userId);
  const { data: row, error } = await (
    remoteId ? query.eq('id', remoteId) : query.eq('is_active', true)
  ).maybeSingle();
  if (error || (remoteId && !row)) return 'local';
  // The schema requires a real height on INSERT. An empty draft's placeholder
  // is never sent as a measurement. Existing profiles only need a spec patch.
  if (!row && profile.heightConfirmed === false) return 'needsHeight';
  const patch: Record<string, unknown> = {
    version: (row?.version ?? 0) + 1,
    privacy: { ...row?.privacy, ...(withMeasurements ? profile.privacy : {}), retainSourcePhoto: false },
  };
  const spec = profile.mannequinSpec;
  if (validSpec(spec)) {
    const clean = {
      ...spec,
      mannequinViews: { frontUrl: null, left34Url: null, right34Url: null },
      retainSourcePhoto: false,
    };
    patch.status = 'ready';
    if (row && !Object.hasOwn(row, 'mannequin_spec')) {
      // Migration 022 has a JSON mesh field but predates the dedicated 3D column.
      patch.mesh = { ...row.mesh, mannequinSpec: clean };
    } else patch.mannequin_spec = clean;
  }
  if (!row || withMeasurements) {
    Object.assign(patch, {
      height_value_cm: profile.height.valueCm,
      height_confidence: profile.height.confidence,
      height_source: profile.height.source,
      height_updated_at: profile.height.updatedAt,
    });
  }
  if (withMeasurements)
    Object.assign(patch, {
      weight_kg: profile.weightKg,
      body_type: profile.bodyType,
      gender: profile.gender,
      measurements: { ...row?.measurements, ...profile.measurements },
    });
  if (useBodyProfileStore.getState().profiles[id]?.userId !== userId) return 'local';
  const insert = () =>
    supabase
      .from('body_profiles')
      .insert({ user_id: userId, is_active: true, ...patch })
      .select('id')
      .single();
  let saved = row
    ? await supabase
        .from('body_profiles')
        .update(patch)
        .eq('user_id', userId)
        .eq('id', row.id)
        .eq('version', row.version)
        .select('id')
        .single()
    : await insert();
  if (
    !row &&
    patch.mannequin_spec &&
    ['42703', 'PGRST204'].includes(saved.error?.code || '') &&
    saved.error?.message.includes('mannequin_spec')
  ) {
    patch.mesh = { mannequinSpec: patch.mannequin_spec };
    delete patch.mannequin_spec;
    saved = await insert();
  }
  if (!saved.data?.id || saved.error) return 'local';
  if (!profile.remoteId) state.updateProfile(id, { remoteId: saved.data.id });
  return 'synced';
}

export async function restoreMannequin(userId: string) {
  const { data: row, error } = await supabase
    .from('body_profiles')
    .select('*')
    .eq('user_id', userId)
    .eq('is_active', true)
    .maybeSingle();
  if (error || !row || (await supabase.auth.getSession()).data.session?.user.id !== userId) return;
  const spec = row.mannequin_spec ?? row.mesh?.mannequinSpec;
  const state = useBodyProfileStore.getState();
  const active = state.activeProfileId && state.profiles[state.activeProfileId];
  if (active && (active.userId !== userId || validSpec(active.mannequinSpec))) return;
  const id = active ? active.id : state.createProfile(userId).id;
  state.updateProfile(id, {
    remoteId: row.id,
    heightConfirmed: true,
    height: {
      valueCm: row.height_value_cm,
      source: row.height_source,
      confidence: row.height_confidence,
      updatedAt: row.height_updated_at,
    },
    weightKg: row.weight_kg ?? undefined,
    bodyType: row.body_type,
    gender: row.gender,
    measurements: row.measurements,
    privacy: { ...row.privacy, retainSourcePhoto: false },
  });
  const coercedSpec = coerceMaleSpec(spec);
  if (coercedSpec) state.setMannequinSpec(id, coercedSpec);
}

export function saveMannequin(userId: string, spec: BodySpec3D) {
  const state = useBodyProfileStore.getState();
  const active = state.activeProfileId && state.profiles[state.activeProfileId];
  const id = active && active.userId === userId ? active.id : state.createProfile(userId).id;
  state.setActive(id);
  state.setMannequinSpec(id, spec);
  return id;
}
