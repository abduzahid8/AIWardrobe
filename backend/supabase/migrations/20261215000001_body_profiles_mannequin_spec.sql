-- Migration: add mannequin_spec JSONB column and 'photo_mannequin_v1' height source
-- Safe to run multiple times (idempotent).

BEGIN;

ALTER TABLE public.body_profiles
    ADD COLUMN IF NOT EXISTS mannequin_spec JSONB;

DO $$
DECLARE
    constraint_rec RECORD;
BEGIN
    FOR constraint_rec IN
        SELECT conname
        FROM pg_constraint c
        JOIN pg_class t ON c.conrelid = t.oid
        JOIN pg_namespace n ON t.relnamespace = n.oid
        WHERE n.nspname = 'public'
          AND t.relname = 'body_profiles'
          AND c.contype = 'c'
          AND pg_get_constraintdef(c.oid) ILIKE '%height_source%'
    LOOP
        EXECUTE format('ALTER TABLE public.body_profiles DROP CONSTRAINT IF EXISTS %I', constraint_rec.conname);
    END LOOP;
END $$;

ALTER TABLE public.body_profiles
    ADD CONSTRAINT body_profiles_height_source_check
    CHECK (height_source IN (
        'manual',
        'apple_measure',
        'photo_sam_3d_body',
        'arkit_height',
        'hybrid',
        'photo_mannequin_v1'
    ));

COMMIT;
