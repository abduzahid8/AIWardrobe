/**
 * Read-only enrichment for Stylist 6's bounded catalog discovery.
 *
 * catalog_discovery_candidates() projects product identity/price but omits
 * shop_catalog.last_seen_at (the date of the last catalog feed import).
 * Without this, even a legitimately observed listing is misreported UNKNOWN.
 *
 * A bounded, service-role-only REST reread attaches that existing field to
 * the *same* active product identity. It does not change prices or stock,
 * invent merchant verification, update the DB, or accept client inventory.
 */
export const CATALOG_OBSERVATION_VERSION = 'catalog-observation-v1';
export const CATALOG_OBSERVATION_MAX_ROWS = 400;
export const CATALOG_OBSERVATION_MAX_IDS_PER_GET = 100;
export const CATALOG_OBSERVATION_MAX_QUERY_ID_BYTES = 5400;
export const CATALOG_OBSERVATION_TIMEOUT_MS = 2200;
export const CATALOG_OBSERVATION_CACHE_MAX_ENTRIES = 2000;
export const CATALOG_OBSERVATION_CACHE_TTL_MS = 90_000;
const SAFE_ID = /^[A-Za-z0-9._-]{1,130}$/;

/**
 * Bounded LRU + TTL cache for read-only catalog metadata / visual profile rows.
 */
export function createCatalogObservationCache({
  maxEntries = CATALOG_OBSERVATION_CACHE_MAX_ENTRIES,
  ttlMs = CATALOG_OBSERVATION_CACHE_TTL_MS,
  nowFn = () => Date.now(),
} = {}) {
  const cap = Math.max(1, Math.floor(Number(maxEntries) || CATALOG_OBSERVATION_CACHE_MAX_ENTRIES));
  const ttl = Math.max(1, Math.floor(Number(ttlMs) || CATALOG_OBSERVATION_CACHE_TTL_MS));
  const store = new Map();

  const get = (key) => {
    const k = String(key);
    const entry = store.get(k);
    if (!entry) return null;
    if (nowFn() - entry.at >= ttl) {
      store.delete(k);
      return null;
    }
    store.delete(k);
    store.set(k, entry);
    return entry.value;
  };

  const set = (key, value) => {
    const k = String(key);
    if (store.has(k)) store.delete(k);
    while (store.size >= cap) {
      const oldest = store.keys().next().value;
      if (oldest === undefined) break;
      store.delete(oldest);
    }
    store.set(k, { value, at: nowFn() });
  };

  return {
    get,
    set,
    delete: (key) => store.delete(String(key)),
    clear: () => store.clear(),
    stats: () => ({ entries: store.size, maxEntries: cap, ttlMs: ttl }),
  };
}

export function catalogObservationBatches(rows) {
  const ids = [];
  const seen = new Set();
  for (const row of rows || []) {
    const id = row?.id;
    if (typeof id !== 'string' || !SAFE_ID.test(id) || seen.has(id) ||
        Object.hasOwn(row, 'last_seen_at')) continue;
    seen.add(id);
    ids.push(id);
  }
  if (ids.length > CATALOG_OBSERVATION_MAX_ROWS) throw new Error('catalog_observation_limit_exceeded');
  const pages = [];
  let page = [], bytes = 0;
  for (const id of ids) {
    const size = encodeURIComponent(id).length + 1;
    if (page.length && (page.length >= CATALOG_OBSERVATION_MAX_IDS_PER_GET ||
        bytes + size > CATALOG_OBSERVATION_MAX_QUERY_ID_BYTES)) {
      pages.push(page);
      page = []; bytes = 0;
    }
    page.push(id); bytes += size;
  }
  if (page.length) pages.push(page);
  return pages;
}

function unchangedIdentity(source, current) {
  if (current?.is_active !== true) return false;
  for (const field of ['name', 'category', 'garment_type', 'currency', 'image_url', 'source_url']) {
    if (source[field] !== current[field]) return false;
  }
  return Number.isFinite(Number(source.price)) &&
    Number(source.price) === Number(current.price);
}

/**
 * Treat read failure as UNKNOWN age for the entire window rather than
 * fabricating a "recent" value. If the reread succeeds but the SKU changed
 * or was deleted/deactivated, exclude that stale discovery snapshot.
 * Successful HTTP responses are not themselves proof of checkout stock.
 */
export async function hydrateCatalogObservations({
  rows, url, serviceKey, fetchImpl = fetch, timeoutMs = CATALOG_OBSERVATION_TIMEOUT_MS, cache = null,
}) {
  if (!Array.isArray(rows) || !rows.length) return Array.isArray(rows) ? rows : [];
  const allBatches = catalogObservationBatches(rows);
  if (!allBatches.length) return rows;
  const eligibleIds = new Set(allBatches.flat());

  const cachedHits = new Map();
  const uncachedRows = [];
  if (cache && typeof cache.get === 'function') {
    const seenUncached = new Set();
    for (const row of rows) {
      const id = row?.id;
      if (!eligibleIds.has(id) || cachedHits.has(id) || seenUncached.has(id)) continue;
      const cached = cache.get(id);
      if (cached && unchangedIdentity(row, cached)) {
        cachedHits.set(id, cached);
      } else {
        seenUncached.add(id);
        uncachedRows.push(row);
      }
    }
  }

  const batches = (cache && typeof cache.get === 'function')
    ? catalogObservationBatches(uncachedRows)
    : allBatches;

  let responseRows = new Map();
  if (batches.length) {
    try {
      const fetched = await Promise.all(batches.map(async (ids) => {
        const endpoint = new URL('/rest/v1/shop_catalog', url);
        endpoint.searchParams.set('select',
          'id,is_active,last_seen_at,name,category,garment_type,price,currency,image_url,source_url');
        endpoint.searchParams.set('id', 'in.(' + ids.join(',') + ')');
        const response = await fetchImpl(endpoint.toString(), {
          method: 'GET',
          headers: { apikey: serviceKey, Authorization: 'Bearer ' + serviceKey },
          redirect: 'error',
          cache: 'no-store',
          signal: AbortSignal.timeout(timeoutMs),
        });
        if (!response.ok) throw new Error('catalog_observation_unavailable');
        const data = await response.json();
        if (!Array.isArray(data) || data.length > ids.length) throw new Error('catalog_observation_invalid');
        const expected = new Set(ids), got = new Set();
        for (const value of data) {
          if (!expected.has(value?.id) || got.has(value.id)) throw new Error('catalog_observation_invalid');
          got.add(value.id);
        }
        return data;
      }));
      responseRows = new Map(fetched.flat().map(item => [item.id, item]));
      if (cache && typeof cache.set === 'function') {
        for (const item of responseRows.values()) {
          if (item?.is_active === true) cache.set(item.id, item);
          else if (typeof cache.delete === 'function') cache.delete(item.id);
        }
      }
    } catch {
      // No partial hydration: all rows remain in the honest UNKNOWN state.
      return rows;
    }
  }
  return rows.flatMap(row => {
    if (!eligibleIds.has(row?.id)) return [row];
    const current = responseRows.get(row.id) ?? cachedHits.get(row.id);
    if (!unchangedIdentity(row, current)) return [];
    const seen = current.last_seen_at;
    const valid = typeof seen === 'string' && Number.isFinite(Date.parse(seen));
    return [{ ...row, last_seen_at: valid ? seen : null }];
  });
}
