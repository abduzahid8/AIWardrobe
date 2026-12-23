-- =============================================================================
-- REVIEW-ONLY DRAFT — DO NOT APPLY UNREVIEWED TO PRODUCTION
-- =============================================================================
-- Proposal: Optional post-trial Free tier weekly AI Outfit allowance (2/week)
-- Baseline: backend/supabase/migrations/027_authoritative_usage.sql
--
-- Why this exists:
--   Currently, after the 7-day Pro trial ends, `effective_subscription_tier`
--   returns 'free', where `aiOutfits` = 0 (hard paywall on every Create Outfit
--   tap). Product may choose to grant free post-trial users a bounded weekly
--   allowance (2 AI outfits per UTC ISO week) to keep returning users engaged
--   in the core styling loop while preserving strong upgrade motivation.
--
-- IMPORTANT — PAIRED CHANGES REQUIRED BEFORE PROMOTING TO `backend/supabase/migrations/`:
--   1. `scripts/validation/security.sql`:
--      - Line 33: Currently asserts `check_and_increment_usage('aiOutfits', -1, 1)`
--        returns `allowed = false` for a free user. Update to assert 2 allowed
--        and the 3rd denied (and bulk `p_amount = 3` denied on first write).
--      - Line 83: Currently asserts `consume_edge_quota(v_user, 'generate-outfits')`
--        returns `false` for a free user. Update to assert 2 allowed and 3rd denied.
--   2. `scripts/validation/production-quota-admission.mjs`:
--      - Line 31 (`free_paid_work_denied`) & Line 49 (`expired_trial_paid_work_denied`):
--        Update assertions to verify the 2/week cap rather than 0/day denial.
--   3. Client UI & Store (`store/subscriptionStore.ts`, `store/dailyUsageStore.ts`,
--      `screens/PaywallScreen.tsx`):
--      - Update `TIER_FEATURES.free.aiOutfits` from `0` to `2` (or weekly quota metadata),
--        update quota-window copy in `PaywallScreen.tsx` (`paywall.postTrialBannerBody`),
--        and confirm `dailyUsageStore` syncs server-returned `{ allowed, used, remaining }`.
--   4. Edge Functions (`generate-outfits`, `aiw-stylist6-node-staging`):
--      - Confirm both endpoints invoke `public.consume_edge_quota(userId, 'generate-outfits')`
--        so the weekly cap is enforced server-side with zero bypass.
-- =============================================================================

begin;

-- 1. Client reservation RPC: grant 'free' users 2 aiOutfits per UTC ISO week.
--    All other features keep their exact UTC daily bucket and limits from 027.
create or replace function public.check_and_increment_usage(
    p_feature text, p_limit integer, p_amount integer default 1
) returns table (allowed boolean, used integer, remaining integer)
language plpgsql security definer set search_path = ''
as $$
declare
    v_user uuid := auth.uid();
    v_today date := (now() at time zone 'utc')::date;
    v_week_start date := date_trunc('week', now() at time zone 'utc')::date;
    v_tier text := 'free';
    v_bucket_day date;
    v_limit integer;
    v_new integer;
begin
    if v_user is null then raise exception 'auth required' using errcode = '42501'; end if;
    if p_amount is null or p_amount < 1 or p_amount > 100 then
        raise exception 'invalid usage amount' using errcode = '22023';
    end if;
    if p_feature is null or p_feature not in ('aiOutfits', 'tryOns', 'wardrobeScans', 'homeSwipes') then
        raise exception 'invalid quota feature' using errcode = '22023';
    end if;

    v_tier := public.effective_subscription_tier(v_user);

    -- Free tier aiOutfits uses a UTC weekly bucket (Monday 00:00 UTC);
    -- all other quotas remain UTC daily buckets.
    v_bucket_day := case
        when v_tier = 'free' and p_feature = 'aiOutfits' then v_week_start
        else v_today
    end;

    v_limit := case
        when v_tier in ('premium', 'vip') then -1
        when v_tier = 'lite' then case p_feature
            when 'tryOns' then 0
            when 'wardrobeScans' then 30
            else -1
        end
        else case p_feature
            when 'aiOutfits' then 2          -- 2/week post-trial free allowance
            when 'homeSwipes' then 3         -- 3/day
            when 'wardrobeScans' then 5      -- 5/day
            else 0                           -- tryOns stays 0
        end
    end;

    -- Keep legacy p_limit parameter for client compatibility; it grants no authority.
    if v_limit = 0 or (v_limit <> -1 and p_amount > v_limit) then
        select c.used into v_new from public.usage_counters c
        where c.user_id = v_user and c.feature = p_feature and c.day = v_bucket_day;
        return query select false, coalesce(v_new, 0), greatest(0, v_limit - coalesce(v_new, 0));
        return;
    end if;

    insert into public.usage_counters as counters(user_id, feature, day, used)
    values (v_user, p_feature, v_bucket_day, p_amount)
    on conflict (user_id, feature, day) do update
      set used = counters.used + p_amount, updated_at = now()
      where v_limit = -1 or counters.used + p_amount <= v_limit
    returning counters.used into v_new;

    if v_new is null then
        select c.used into v_new from public.usage_counters c
        where c.user_id = v_user and c.feature = p_feature and c.day = v_bucket_day;
        return query select false, coalesce(v_new, 0), greatest(0, v_limit - coalesce(v_new, 0));
        return;
    end if;

    return query select true, v_new, case when v_limit = -1 then -1 else greatest(0, v_limit - v_new) end;
end;
$$;
revoke execute on function public.check_and_increment_usage(text, integer, integer) from public, anon;
grant execute on function public.check_and_increment_usage(text, integer, integer) to authenticated;

-- 2. Independent server-side Edge quota meter: mirror the exact 2/week free allowance
--    for 'generate-outfits' so skipping client RPC cannot bypass the weekly cap.
create or replace function public.consume_edge_quota(p_user uuid, p_endpoint text)
returns boolean language plpgsql security definer set search_path = '' as $$
declare
    v_tier text := public.effective_subscription_tier(p_user);
    v_today date := (now() at time zone 'utc')::date;
    v_week_start date := date_trunc('week', now() at time zone 'utc')::date;
    v_feature text;
    v_bucket_day date;
    v_limit integer;
    v_used integer;
begin
    if p_user is null then return false; end if;
    if p_endpoint in ('ai-chat', 'analyze-outfit') then return v_tier <> 'free'; end if;
    if p_endpoint = 'create-trip-plan' then return v_tier in ('premium', 'vip'); end if;

    v_feature := case p_endpoint
        when 'ai-process' then 'wardrobeScans'
        when 'generate-outfits' then 'aiOutfits'
        when 'try-on' then 'tryOns'
    end;
    if v_feature is null then return false; end if;

    v_bucket_day := case
        when v_tier = 'free' and v_feature = 'aiOutfits' then v_week_start
        else v_today
    end;

    v_limit := case
        when v_tier in ('premium', 'vip') then -1
        when v_tier = 'lite' then case v_feature
            when 'tryOns' then 0
            when 'wardrobeScans' then 30
            else -1
        end
        else case v_feature
            when 'aiOutfits' then 2          -- 2/week post-trial free allowance
            when 'wardrobeScans' then 5      -- 5/day
            else 0                           -- tryOns stays 0
        end
    end;

    if v_limit = 0 then return false; end if;

    insert into public.usage_counters as counters(user_id, feature, day, used)
    values (p_user, 'edge:' || v_feature, v_bucket_day, 1)
    on conflict (user_id, feature, day) do update
      set used = counters.used + 1, updated_at = now()
      where v_limit = -1 or counters.used < v_limit
    returning counters.used into v_used;

    return v_used is not null;
end;
$$;
revoke execute on function public.consume_edge_quota(uuid, text) from public, anon, authenticated;
grant execute on function public.consume_edge_quota(uuid, text) to service_role;

-- 3. Extend usage_counters retention from 2 days to 14 days so Monday-anchored
--    weekly buckets (`v_week_start`) are NEVER pruned mid-week!
--    (Previously 027 pruned `day < today - 2`, which would delete Monday's weekly
--    counter on Wednesday and accidentally reset the weekly cap.)
create or replace function public.prune_usage_counters()
returns void language sql security definer set search_path = '' as $$
    delete from public.usage_counters where day < (now() at time zone 'utc')::date - 14;
$$;
revoke execute on function public.prune_usage_counters() from public, anon, authenticated;
grant execute on function public.prune_usage_counters() to service_role;

commit;

-- =============================================================================
-- ROLLBACK REFERENCE:
--   Re-apply `backend/supabase/migrations/027_authoritative_usage.sql` to restore
--   free.aiOutfits = 0 and 2-day pruning retention.
-- =============================================================================
