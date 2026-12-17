import { supabase } from '../../lib/supabase';
import useBodyProfileStore from '../../store/bodyProfileStore';
import { adjustFit, manualSpec } from '../../src/services/mannequinFit';
import { restoreMannequin, saveMannequin, syncProfile } from '../../src/services/mannequinProfile';

const user = 'owner';
const original = manualSpec('male');
const cloud = {
  select: jest.fn().mockReturnThis(),
  eq: jest.fn().mockReturnThis(),
  maybeSingle: jest.fn(),
  update: jest.fn().mockReturnThis(),
  insert: jest.fn().mockReturnThis(),
  single: jest.fn(),
};
beforeEach(() => {
  jest.clearAllMocks();
  useBodyProfileStore.getState().reset();
  (supabase.auth.getSession as jest.Mock).mockResolvedValue({ data: { session: { user: { id: user } } } });
  (supabase.from as jest.Mock).mockReturnValue(cloud);
  cloud.single.mockResolvedValue({ data: { id: 'remote' } });
});
it('patches the owned version, clears cached links and never updates physical measurements on slider edits', async () => {
  const id = saveMannequin(user, adjustFit(original, { build: 3 }));
  cloud.maybeSingle.mockResolvedValue({ data: { id: 'remote', version: 4, mannequin_spec: null } });
  expect(await syncProfile(id)).toBe('synced');
  expect(supabase.from).toHaveBeenCalledWith('body_profiles');
  expect(cloud.eq).toHaveBeenCalledWith('user_id', user);
  expect(cloud.eq).toHaveBeenCalledWith('version', 4);
  const patch = cloud.update.mock.calls[0][0];
  expect(patch).toMatchObject({
    version: 5,
    privacy: { retainSourcePhoto: false },
    mannequin_spec: { mannequinBucketId: 'm_h1_sh1_wt1_b3', mannequinViews: { frontUrl: null } },
  });
  expect(patch).not.toHaveProperty('gender');
  expect(patch).not.toHaveProperty('height_value_cm');
  expect(patch).not.toHaveProperty('measurements');
  expect(useBodyProfileStore.getState().profiles[id].remoteId).toBe('remote');
});

it('does not upload an empty profile placeholder or write across accounts', async () => {
  cloud.maybeSingle.mockResolvedValue({ data: null });
  expect(await syncProfile(saveMannequin(user, original))).toBe('needsHeight');
  expect(await syncProfile(saveMannequin('other', original))).toBe('local');
  expect(cloud.insert).not.toHaveBeenCalled();
  expect(cloud.update).not.toHaveBeenCalled();
});

it('supports older profiles and retains existing mesh metadata without a migration', async () => {
  cloud.maybeSingle.mockResolvedValue({
    data: {
      id: 'remote',
      version: 2,
      height_value_cm: 181,
      mesh: { version: 'existing', mannequinSpec: original },
    },
  });
  await restoreMannequin(user);
  const id = useBodyProfileStore.getState().activeProfileId!;
  expect(useBodyProfileStore.getState().profiles[id].mannequinSpec).toEqual(original);
  const updated = adjustFit(original, { taper: 2 });
  saveMannequin(user, updated);
  expect(await syncProfile(id)).toBe('synced');
  expect(cloud.update.mock.calls[0][0].mesh).toEqual({ version: 'existing', mannequinSpec: updated });
});

it('silently migrates legacy female bucket specs to male on restore', async () => {
  const legacyFemale = { ...original, genderModel: 'female', mannequinBucketId: 'f_h1_sh1_wt1_b1' };
  cloud.maybeSingle.mockResolvedValue({
    data: { id: 'remote', version: 1, height_value_cm: 175, mannequin_spec: legacyFemale },
  });
  await restoreMannequin(user);
  const id = useBodyProfileStore.getState().activeProfileId!;
  expect(useBodyProfileStore.getState().profiles[id].mannequinSpec).toMatchObject({
    genderModel: 'male',
    mannequinBucketId: 'm_h1_sh1_wt1_b1',
  });
});
