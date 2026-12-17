-- Scale hardening migration for production (sxzdnsondpdofvupohhd)
-- 1. Drop 8 exact duplicate indexes on high-write user tables
DROP INDEX IF EXISTS public.idx_clothing_items_user;
DROP INDEX IF EXISTS public.idx_clothing_items_category;
DROP INDEX IF EXISTS public.idx_clothing_items_user_created;
DROP INDEX IF EXISTS public.idx_payments_user;
DROP INDEX IF EXISTS public.promo_redemptions_code_idx;
DROP INDEX IF EXISTS public.idx_saved_outfits_user;
DROP INDEX IF EXISTS public.idx_subscriptions_active;
DROP INDEX IF EXISTS public.idx_wear_logs_user_date;

-- 2. Consolidate multiple permissive SELECT policies on hot read tables
--    Keep exact access semantics: anon sees active rows only;
--    authenticated sees active rows OR all rows if is_admin();
--    writes remain restricted to authenticated is_admin().

-- public.featured_capsules
DROP POLICY IF EXISTS featured_capsules_public_read ON public.featured_capsules;
DROP POLICY IF EXISTS featured_capsules_admin_write ON public.featured_capsules;
CREATE POLICY featured_capsules_anon_read ON public.featured_capsules
  FOR SELECT TO anon USING (is_active = true);
CREATE POLICY featured_capsules_authenticated_read ON public.featured_capsules
  FOR SELECT TO authenticated USING (is_active = true OR (SELECT public.is_admin()));
CREATE POLICY featured_capsules_admin_insert ON public.featured_capsules
  FOR INSERT TO authenticated WITH CHECK ((SELECT public.is_admin()));
CREATE POLICY featured_capsules_admin_update ON public.featured_capsules
  FOR UPDATE TO authenticated USING ((SELECT public.is_admin())) WITH CHECK ((SELECT public.is_admin()));
CREATE POLICY featured_capsules_admin_delete ON public.featured_capsules
  FOR DELETE TO authenticated USING ((SELECT public.is_admin()));

-- public.guide_page
DROP POLICY IF EXISTS "Anyone can read active guide content" ON public.guide_page;
DROP POLICY IF EXISTS "Admin users can manage guide content" ON public.guide_page;
CREATE POLICY guide_page_anon_read ON public.guide_page
  FOR SELECT TO anon USING (is_active = true);
CREATE POLICY guide_page_authenticated_read ON public.guide_page
  FOR SELECT TO authenticated USING (is_active = true OR (SELECT public.is_admin()));
CREATE POLICY guide_page_admin_insert ON public.guide_page
  FOR INSERT TO authenticated WITH CHECK ((SELECT public.is_admin()));
CREATE POLICY guide_page_admin_update ON public.guide_page
  FOR UPDATE TO authenticated USING ((SELECT public.is_admin())) WITH CHECK ((SELECT public.is_admin()));
CREATE POLICY guide_page_admin_delete ON public.guide_page
  FOR DELETE TO authenticated USING ((SELECT public.is_admin()));

-- public.home_occasions
DROP POLICY IF EXISTS home_occasions_public_read ON public.home_occasions;
DROP POLICY IF EXISTS home_occasions_admin_write ON public.home_occasions;
CREATE POLICY home_occasions_anon_read ON public.home_occasions
  FOR SELECT TO anon USING (is_active = true);
CREATE POLICY home_occasions_authenticated_read ON public.home_occasions
  FOR SELECT TO authenticated USING (is_active = true OR (SELECT public.is_admin()));
CREATE POLICY home_occasions_admin_insert ON public.home_occasions
  FOR INSERT TO authenticated WITH CHECK ((SELECT public.is_admin()));
CREATE POLICY home_occasions_admin_update ON public.home_occasions
  FOR UPDATE TO authenticated USING ((SELECT public.is_admin())) WITH CHECK ((SELECT public.is_admin()));
CREATE POLICY home_occasions_admin_delete ON public.home_occasions
  FOR DELETE TO authenticated USING ((SELECT public.is_admin()));

-- public.inspo_looks
DROP POLICY IF EXISTS inspo_looks_public_read ON public.inspo_looks;
DROP POLICY IF EXISTS inspo_looks_admin_manage ON public.inspo_looks;
CREATE POLICY inspo_looks_anon_read ON public.inspo_looks
  FOR SELECT TO anon USING (is_active = true);
CREATE POLICY inspo_looks_authenticated_read ON public.inspo_looks
  FOR SELECT TO authenticated USING (is_active = true OR (SELECT public.is_admin()));
CREATE POLICY inspo_looks_admin_insert ON public.inspo_looks
  FOR INSERT TO authenticated WITH CHECK ((SELECT public.is_admin()));
CREATE POLICY inspo_looks_admin_update ON public.inspo_looks
  FOR UPDATE TO authenticated USING ((SELECT public.is_admin())) WITH CHECK ((SELECT public.is_admin()));
CREATE POLICY inspo_looks_admin_delete ON public.inspo_looks
  FOR DELETE TO authenticated USING ((SELECT public.is_admin()));

-- public.inspo_look_products
DROP POLICY IF EXISTS inspo_look_products_public_read ON public.inspo_look_products;
DROP POLICY IF EXISTS inspo_look_products_admin_manage ON public.inspo_look_products;
CREATE POLICY inspo_look_products_anon_read ON public.inspo_look_products
  FOR SELECT TO anon USING (
    is_active = true
    AND EXISTS (
      SELECT 1 FROM public.inspo_looks l
      WHERE l.id = inspo_look_products.look_id AND l.is_active = true
    )
  );
CREATE POLICY inspo_look_products_authenticated_read ON public.inspo_look_products
  FOR SELECT TO authenticated USING (
    (
      is_active = true
      AND EXISTS (
        SELECT 1 FROM public.inspo_looks l
        WHERE l.id = inspo_look_products.look_id AND l.is_active = true
      )
    )
    OR (SELECT public.is_admin())
  );
CREATE POLICY inspo_look_products_admin_insert ON public.inspo_look_products
  FOR INSERT TO authenticated WITH CHECK ((SELECT public.is_admin()));
CREATE POLICY inspo_look_products_admin_update ON public.inspo_look_products
  FOR UPDATE TO authenticated USING ((SELECT public.is_admin())) WITH CHECK ((SELECT public.is_admin()));
CREATE POLICY inspo_look_products_admin_delete ON public.inspo_look_products
  FOR DELETE TO authenticated USING ((SELECT public.is_admin()));

-- public.shop_catalog
DROP POLICY IF EXISTS shop_catalog_public_read ON public.shop_catalog;
DROP POLICY IF EXISTS shop_catalog_admin_write ON public.shop_catalog;
CREATE POLICY shop_catalog_anon_read ON public.shop_catalog
  FOR SELECT TO anon USING (is_active = true);
CREATE POLICY shop_catalog_authenticated_read ON public.shop_catalog
  FOR SELECT TO authenticated USING (is_active = true OR (SELECT public.is_admin()));
CREATE POLICY shop_catalog_admin_insert ON public.shop_catalog
  FOR INSERT TO authenticated WITH CHECK ((SELECT public.is_admin()));
CREATE POLICY shop_catalog_admin_update ON public.shop_catalog
  FOR UPDATE TO authenticated USING ((SELECT public.is_admin())) WITH CHECK ((SELECT public.is_admin()));
CREATE POLICY shop_catalog_admin_delete ON public.shop_catalog
  FOR DELETE TO authenticated USING ((SELECT public.is_admin()));
