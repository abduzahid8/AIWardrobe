-- Speed up public.catalog_discovery_candidates by avoiding full Seq Scans on
-- catalog_garment_intelligence during the unenriched anti-join and keeping
-- window-sort CTEs narrow (projecting only <= p_limit final rows before
-- joining full shop_catalog / intelligence JSONB).
-- Preserves exact signature, STABLE, SET search_path TO '', SECURITY INVOKER,
-- GRANTs, and identical output rows/ordering.

CREATE INDEX IF NOT EXISTS catalog_intelligence_v1_product_idx
  ON public.catalog_garment_intelligence (product_id)
  WHERE version = 1;

CREATE INDEX IF NOT EXISTS catalog_intelligence_v1_slot_product_idx
  ON public.catalog_garment_intelligence (slot, product_id)
  WHERE version = 1;

CREATE OR REPLACE FUNCTION public.catalog_discovery_candidates(
  p_slot text DEFAULT 'all'::text,
  p_source text DEFAULT 'all'::text,
  p_search text DEFAULT ''::text,
  p_seed text DEFAULT '0'::text,
  p_limit integer DEFAULT 100,
  p_offset integer DEFAULT 0,
  p_currency text DEFAULT NULL::text,
  p_max_price numeric DEFAULT NULL::numeric,
  p_context jsonb DEFAULT '{}'::jsonb
)
 RETURNS SETOF jsonb
 LANGUAGE plpgsql
 STABLE
 SET search_path TO ''
AS $function$
declare
  rates jsonb:=p_context->'rates'; target_currency text:=p_context->>'currency';
  cap numeric; search_query tsquery; c text;
begin
  if p_slot is null or p_slot not in ('all','top','outerwear','bottom','shoes','dresses','accessory','outfits')
    or p_source is null or length(p_source)>256 or p_search is null or length(p_search)>256
    or p_seed is null or length(p_seed)>128 or p_limit is null or p_limit<1 or p_limit>100
    or p_offset is null or p_offset<0 or p_offset>500000
    or (p_currency is not null and p_currency not in ('UZS','USD','EUR','GBP'))
    or (p_max_price is not null and (p_currency is null or p_max_price<0 or p_max_price>='Infinity'::numeric))
    or p_context is null or jsonb_typeof(p_context)<>'object' or octet_length(p_context::text)>4096 then
      raise exception using errcode='22023',message='invalid_catalog_discovery';
  end if;
  if p_context?'budget' then
    if jsonb_typeof(p_context->'budget')<>'number' or target_currency is null or target_currency not in ('UZS','USD','EUR','GBP') then
      raise exception using errcode='22023',message='invalid_catalog_budget';
    end if;
    cap:=(p_context->>'budget')::numeric;
    if cap<0 or cap>='Infinity'::numeric then raise exception using errcode='22023',message='invalid_catalog_budget';end if;
  end if;
  if rates is not null then
    -- FX evidence is supplied only by the server's request-scoped reference.
    if current_user<>'service_role' then raise exception using errcode='42501',message='catalog_rates_require_service';end if;
    foreach c in array array['UZS','USD','EUR','GBP'] loop
      if jsonb_typeof(rates->c) is distinct from 'number' or (rates->>c)::numeric<=0 or (rates->>c)::numeric>1000000000000 then
        raise exception using errcode='22023',message='invalid_catalog_rates';
      end if;
    end loop;
    if (rates->>'UZS')::numeric<>1 then raise exception using errcode='22023',message='invalid_catalog_rates';end if;
  end if;
  if p_search<>'' then
    select pg_catalog.to_tsquery('simple',string_agg(pg_catalog.quote_literal(token)||':*',' & ')) into search_query
      from unnest(regexp_split_to_array(lower(p_search),'[^[:alnum:]]+')) token where token<>'';
  end if;
  return query
  with enriched as materialized (
    select s.id,s.name,s.description,s.image_url,s.garment_type,s.price,s.currency,s.source,
      i.slot as fashion_slot,i.subtype,i.formality,
      coalesce(i.intelligence#>>'{descriptor,color}','unknown') as desc_color,
      coalesce(i.intelligence#>>'{descriptor,volume}','unknown') as desc_volume
    from public.catalog_garment_intelligence i
    join public.shop_catalog s on s.id=i.product_id
    where i.version=1 and s.is_active and (p_slot='all' or i.slot=p_slot)
      and (search_query is null or i.search_document@@search_query)
  ), unenriched as materialized (
    select s.id,s.name,s.brand,s.description,s.image_url,s.garment_type,s.price,s.currency,s.source,
      case when s.garment_type='shoes' or s.category='shoes' then 'shoes'
        when s.garment_type='lower_body' or s.category='bottoms' then 'bottom'
        when s.garment_type='outerwear' or s.category='outerwear' or s.name ~* '\m(jacket|coat|blazer|cardigan|sweater|overshirt)\M' then 'outerwear'
        when s.garment_type='upper_body' or s.category='tops' then 'top'
        else coalesce(s.garment_type,'other') end as fashion_slot,
      'unknown'::text as subtype,'unknown'::text as formality,
      'unknown'::text as desc_color,'unknown'::text as desc_volume
    from public.shop_catalog s
    where s.is_active and not exists(
      select 1 from public.catalog_garment_intelligence i where i.product_id=s.id and i.version=1
    )
  ), normalized as (
    select id,name,description,image_url,garment_type,price,currency,source,
      fashion_slot,subtype,formality,desc_color,desc_volume
    from enriched
    union all
    select id,name,description,image_url,garment_type,price,currency,source,
      fashion_slot,subtype,formality,desc_color,desc_volume
    from unenriched
    where (p_slot='all' or fashion_slot=p_slot)
      and (search_query is null or pg_catalog.to_tsvector('simple',concat_ws(' ',name,brand,description))@@search_query)
  ), eligible as (
    select n.id,n.fashion_slot,n.subtype,n.currency,n.price,n.desc_color,n.desc_volume,
      case when cap is null then null
        when rates is null and upper(n.currency)=target_currency then n.price
        when rates is not null and upper(n.currency) in ('UZS','USD','EUR','GBP') then n.price*(rates->>upper(n.currency))::numeric/(rates->>target_currency)::numeric
        else null end as cost,
      case when n.subtype in (select jsonb_array_elements_text(case when jsonb_typeof(p_context->'preferredSubtypes')='array' then p_context->'preferredSubtypes' else '[]'::jsonb end)) then 2 else 0 end
        +case when n.formality=p_context->>'dressCode' then 1 else 0 end as relevance
    from normalized n where (p_slot='all' or n.fashion_slot=p_slot)
      -- Authoritative shop source type is a hard invariant for purchasable footwear.
      and (p_slot <> 'shoes' or n.garment_type = 'shoes')
      and (p_source='all' or n.source=p_source)
      and (p_currency is null or n.currency=p_currency)
      and (p_max_price is null or (n.price>0 and n.price<=p_max_price))
      and n.price>0 and n.price<'Infinity'::numeric and coalesce(n.image_url,'')<>''
      and (n.source||' '||n.description) ~* '(no[-[:space:]]?model|no[-[:space:]]?mannequin|product[-[:space:]]?only|plain[-[:space:]]?background|white[-[:space:]]?(bg|background)|elegant-menswear-2026|thursday-official-products)'
      and not (n.name||' '||n.description) ~* '(\m(photo|image)[[:space:]]+(shows?|features?)\M[^.]*\m(model|mannequin)\M|\mgarment[[:space:]]+worn[[:space:]]+by[[:space:]]+(a[[:space:]]+)?(male[[:space:]]+)?model\M|\mmodel[[:space:]]+(styled|wearing|wears)\M)'
      and (p_context->>'dressCode' is distinct from 'formal' or n.formality in ('formal','unknown'))
  ), affordable as (
    select e.* from eligible e where cap is null or (e.cost is not null and e.cost<=cap)
  ), diversified as (
    select a.id,a.fashion_slot,a.cost,a.relevance,
      row_number() over(partition by a.fashion_slot,a.currency order by a.price,a.id) as price_floor,
      row_number() over(partition by a.fashion_slot,a.subtype,a.desc_color,a.desc_volume
        order by a.relevance desc,md5(a.id||p_seed),a.id) as role_rank
    from affordable a
  ), ranked as (
    select d.id,d.fashion_slot,d.cost,
      row_number() over(order by (d.price_floor=1) desc,d.relevance desc,d.role_rank,md5(d.id||p_seed),d.id) as ord
    from diversified d
    order by (d.price_floor=1) desc,d.relevance desc,d.role_rank,md5(d.id||p_seed),d.id
    limit p_limit offset p_offset
  )
  select jsonb_build_object('id',s.id,'name',s.name,'brand',s.brand,'description',s.description,
    'image_url',s.image_url,'garment_type',s.garment_type,'category',s.category,'price',s.price,'currency',s.currency,
    'source',s.source,'source_url',s.source_url,'external_id',s.external_id,
    'fashion_slot',r.fashion_slot,'fashion_intelligence',i.intelligence,'_budget_cost',r.cost::text)
  from ranked r
  join public.shop_catalog s on s.id=r.id
  left join public.catalog_garment_intelligence i on i.product_id=r.id and i.version=1
  order by r.ord;
end; $function$;

revoke all on function public.catalog_discovery_candidates(text,text,text,text,integer,integer,text,numeric,jsonb) from public,anon,authenticated;
grant execute on function public.catalog_discovery_candidates(text,text,text,text,integer,integer,text,numeric,jsonb) to anon,authenticated,service_role;
ANALYZE public.catalog_garment_intelligence;
notify pgrst, 'reload schema';
