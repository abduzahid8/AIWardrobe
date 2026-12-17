-- Service-role-only Vault lookup helper for the mannequin-tryon Edge Function.
BEGIN;

CREATE OR REPLACE FUNCTION public.get_tryon_vault_secret(p_name text)
RETURNS text
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = ''
AS $$
DECLARE
    v_secret text;
BEGIN
    IF p_name NOT IN ('CLOUDFLARE_TRYON_URL', 'API_PROXY_SHARED_SECRET') THEN
        RAISE EXCEPTION 'disallowed secret name';
    END IF;
    SELECT decrypted_secret
      INTO v_secret
      FROM vault.decrypted_secrets
     WHERE name = p_name
     LIMIT 1;
    RETURN v_secret;
END;
$$;

REVOKE ALL ON FUNCTION public.get_tryon_vault_secret(text) FROM PUBLIC, anon, authenticated;
GRANT EXECUTE ON FUNCTION public.get_tryon_vault_secret(text) TO service_role;

COMMIT;
