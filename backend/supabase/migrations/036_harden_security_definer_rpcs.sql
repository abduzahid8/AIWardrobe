-- ============================================================================
-- Migration 036: Harden SECURITY DEFINER RPCs
-- Status: DRAFT — do NOT run automatically. Coordinator should verify RLS
--         and active client callers before applying to sxzdnsondpdofvupohhd.
--
-- Reviews all 7 Supabase advisor lints for SECURITY DEFINER executability:
--   anon:
--     1. public.is_username_available(text)
--   authenticated:
--     2. public.authorize_home_swipe(text, date)
--     3. public.check_and_increment_usage(text, integer, integer)
--     4. public.get_subscription_status()
--     5. public.get_usage_today(text)
--     6. public.is_username_available(text)
--     7. public.record_brand_click(text, text, text, numeric, text, text, text)
-- ============================================================================

begin;

-- 1. public.get_usage_today(text)
--    No active mobile app code calls this RPC directly (only validation scripts
--    under scripts/validation/). Restrict to service_role to remove an
--    unnecessary authenticated SECURITY DEFINER surface.
revoke execute on function public.get_usage_today(text) from public, anon, authenticated;
grant execute on function public.get_usage_today(text) to service_role;

-- 2. public.get_subscription_status()
--    Verified live RLS on public.profiles (SELECT: auth.uid() = id) and
--    public.subscriptions (SELECT: auth.uid() = user_id, role authenticated)
--    allows switching safely to SECURITY INVOKER while keeping the exact
--    signature and return type.
--    Hardening: switch to SECURITY INVOKER and lock search_path to ''.
alter function public.get_subscription_status() security invoker;
alter function public.get_subscription_status() set search_path = '';
revoke execute on function public.get_subscription_status() from public, anon;
grant execute on function public.get_subscription_status() to authenticated, service_role;

-- 3. public.record_brand_click(...)
--    Verified live RLS on public.brand_clicks (INSERT: auth.uid() = user_id)
--    allows switching safely to SECURITY INVOKER while preserving the exact
--    signature and return type.
--    Hardening: switch to SECURITY INVOKER, reject unauthenticated callers
--    (auth.uid() is null), enforce bounded lengths on all text inputs, and
--    keep search_path = ''.
create or replace function public.record_brand_click(
    p_item_id text,
    p_brand text,
    p_product_name text default '',
    p_price numeric default 0,
    p_currency text default 'USD',
    p_source text default 'app',
    p_device_type text default null
)
returns uuid
language plpgsql
security invoker
set search_path = ''
as $$
declare
    v_user uuid := auth.uid();
    v_click_id uuid;
begin
    if v_user is null then
        raise exception 'auth required' using errcode = '42501';
    end if;
    if p_item_id is null or length(btrim(p_item_id)) = 0 or length(p_item_id) > 200 then
        raise exception 'invalid item_id' using errcode = '22023';
    end if;
    if p_brand is null or length(btrim(p_brand)) = 0 or length(p_brand) > 120 then
        raise exception 'invalid brand' using errcode = '22023';
    end if;
    if length(coalesce(p_product_name, '')) > 300 then
        raise exception 'invalid product_name' using errcode = '22023';
    end if;
    if p_price is null or p_price < 0 then
        raise exception 'invalid price' using errcode = '22023';
    end if;
    if length(coalesce(p_currency, '')) > 10 then
        raise exception 'invalid currency' using errcode = '22023';
    end if;
    if length(coalesce(p_source, '')) > 50 then
        raise exception 'invalid source' using errcode = '22023';
    end if;
    if p_device_type is not null and length(p_device_type) > 30 then
        raise exception 'invalid device_type' using errcode = '22023';
    end if;

    insert into public.brand_clicks (
        user_id,
        item_id,
        brand,
        product_name,
        price,
        currency,
        source,
        device_type
    ) values (
        v_user,
        btrim(p_item_id),
        btrim(p_brand),
        coalesce(p_product_name, ''),
        p_price,
        coalesce(nullif(btrim(p_currency), ''), 'USD'),
        coalesce(nullif(btrim(p_source), ''), 'app'),
        p_device_type
    )
    returning id into v_click_id;

    return v_click_id;
end;
$$;
revoke execute on function public.record_brand_click(text, text, text, numeric, text, text, text) from public, anon;
grant execute on function public.record_brand_click(text, text, text, numeric, text, text, text) to authenticated, service_role;

-- 4. Functions intentionally KEPT as SECURITY DEFINER (no change needed):
--    - public.authorize_home_swipe(text, date): MUST stay SECURITY DEFINER +
--      executable by `authenticated` because it atomically enforces daily
--      tier-based swipe quotas in public.usage_counters + idempotent receipts
--      in public.home_swipe_receipts (already `set search_path = ''`, revoked
--      from public/anon).
--    - public.check_and_increment_usage(text, integer, integer): MUST stay
--      SECURITY DEFINER + executable by `authenticated` because it computes
--      authoritative server limits via effective_subscription_tier(auth.uid())
--      and atomically increments public.usage_counters (already `set search_path = ''`,
--      revoked from public/anon; client-supplied p_limit grants no authority).
--
-- 5. public.is_username_available(text) — DEFER `anon` revoke!
--    DO NOT revoke from `anon` in this migration yet: store/auth.ts calls
--    assertHandleAvailable(normalizedUsername) -> is_username_available BEFORE
--    supabase.auth.signUp() during new-user registration (~line 583).
--    Revoking `anon` immediately would break signup in already-shipped iOS
--    builds. Wait for a future iOS release that moves pre-signup availability
--    checks to a rate-limited Edge Function before executing:
--      -- revoke execute on function public.is_username_available(text) from anon;

commit;
