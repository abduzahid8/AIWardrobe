/** One supported JSON-mode call. This is a ranker, never a garment generator.
 * NVIDIA Nemotron 3.5 supports json_object and enable_thinking:false; no
 * speculative json_schema/tool contract or legacy outfit parser is involved.
 */
export type RankingProvider = 'nvidia' | 'cloudflare' | 'openrouter';

export const DEFAULT_NVIDIA_RANKING_MODEL = 'nvidia/nemotron-3.5-lightning-30b-a3b';
export const RETIRED_NVIDIA_RANKING_MODELS = new Set<string>([
  'meta/llama-3.2-11b-vision-instruct',
  'meta/llama-3.1-8b-instruct',
]);
export const NVIDIA_FALLBACK_RANKING_MODELS = [
  'nvidia/nemotron-3.5-lightning-30b-a3b',
  'nvidia/nemotron-3.5-super-vl-120b-a12b',
] as const;
export const DEFAULT_CLOUDFLARE_RANKING_MODEL = '@cf/mistralai/mistral-small-3.1-24b-instruct';
export const DEFAULT_OPENROUTER_RANKING_MODEL = 'google/gemini-2.5-flash-lite';

export function resolveNvidiaRankingModel(input?: string | null): string {
  const model = (input || '').trim();
  if (!model || RETIRED_NVIDIA_RANKING_MODELS.has(model.toLowerCase())) {
    return DEFAULT_NVIDIA_RANKING_MODEL;
  }
  return model;
}

export interface RankingStatus {
  provider: RankingProvider;
  model: string;
  status: string;
  expected?: number;
  received?: number;
  duplicates?: number;
  unknown?: number;
  /** Set only when a contract-violating response was safely repaired. */
  repaired?: boolean;
  droppedUnknown?: number;
  filledMissing?: number;
  finishReason?: string;
}
/** Extract the first complete JSON object from a response that may carry
 * surrounding prose or code fences. Returns null when no object is found. */
function extractJsonObject(raw: string): string | null {
  const text = raw
    .trim()
    .replace(/^```(?:json)?\s*/i, '')
    .replace(/\s*```$/, '');
  const start = text.indexOf('{');
  const end = text.lastIndexOf('}');
  if (start === -1 || end === -1 || end <= start) return null;
  return text.slice(start, end + 1);
}
export function validateLookRanking(raw: string, allowedIds: readonly string[]) {
  let parsed: unknown;
  try {
    const body = extractJsonObject(raw);
    if (!body) return { ids: null, status: 'invalid_json' };
    parsed = JSON.parse(body);
  } catch {
    return { ids: null, status: 'invalid_json' };
  }
  if (
    !parsed ||
    typeof parsed !== 'object' ||
    Array.isArray(parsed) ||
    Object.keys(parsed).length !== 1 ||
    !('rankedLookIds' in parsed) ||
    !Array.isArray(parsed.rankedLookIds) ||
    parsed.rankedLookIds.some((id) => typeof id !== 'string')
  )
    return { ids: null, status: 'invalid_schema' };
  const ids = parsed.rankedLookIds as string[],
    allowed = new Set(allowedIds);
  const duplicates = ids.length - new Set(ids).size,
    unknown = ids.filter((id) => !allowed.has(id)).length;
  const details = { expected: allowed.size, received: ids.length, duplicates, unknown };
  if (ids.length !== allowed.size || duplicates || unknown)
    return { ids: null, status: 'rank_contract_mismatch', ...details };
  return { ids, status: 'ok', ...details };
}
/**
 * Safe deterministic recovery for contract-violating ranking responses.
 *
 * - Preserves every valid unique ID in the provider's own best-first order.
 * - Never accepts unknown IDs or invented products: they are dropped, not stored.
 * - Fills missing positions only from genuinely eligible shortlist members
 *   (the `allowedIds` order, which is the deterministic scorer's order), so
 *   the repaired tail is exactly what the fallback would have produced.
 * - Refuses repair when the response carries too little provider signal
 *   (fewer than half the shortlist as valid unique IDs) or no usable IDs at
 *   all — those remain a full deterministic fallback.
 *
 * Returns the repaired full-length ordering with status `repaired_hybrid`,
 * or `{ ids: null, status }` with the original failure status when the
 * response cannot be safely repaired.
 */
export function repairLookRanking(raw: string, allowedIds: readonly string[]) {
  const validation = validateLookRanking(raw, allowedIds);
  if (validation.ids) return { ...validation, repaired: false as const };
  if (validation.status !== 'rank_contract_mismatch') return { ...validation, repaired: false as const };
  let parsed: { rankedLookIds: string[] };
  try {
    const body = extractJsonObject(raw);
    if (!body) return { ...validation, repaired: false as const };
    parsed = JSON.parse(body) as { rankedLookIds: string[] };
  } catch {
    return { ...validation, repaired: false as const };
  }
  if (!parsed || !Array.isArray(parsed.rankedLookIds)) return { ...validation, repaired: false as const };
  const allowed = new Set(allowedIds);
  const seen = new Set<string>();
  const ordered: string[] = [];
  let droppedUnknown = 0;
  for (const id of parsed.rankedLookIds) {
    if (typeof id !== 'string' || !allowed.has(id)) {
      droppedUnknown += 1;
      continue;
    }
    if (seen.has(id)) continue;
    seen.add(id);
    ordered.push(id);
  }
  // Too little provider signal to preserve: fall back fully rather than
  // amplifying one or two noisy positions into a full ordering.
  if (ordered.length === 0 || ordered.length < Math.ceil(allowed.size / 2)) {
    return { ...validation, repaired: false as const };
  }
  const filled: string[] = [];
  for (const id of allowedIds) {
    if (!seen.has(id)) {
      seen.add(id);
      filled.push(id);
    }
  }
  const ids = [...ordered, ...filled];
  if (ids.length !== allowed.size) return { ...validation, repaired: false as const };
  return {
    ids,
    status: 'repaired_hybrid',
    expected: allowed.size,
    received: parsed.rankedLookIds.length,
    duplicates: parsed.rankedLookIds.length - new Set(parsed.rankedLookIds).size,
    unknown: droppedUnknown,
    repaired: true as const,
    droppedUnknown,
    filledMissing: filled.length,
  };
}
export function nvidiaRankingBody(
  model: string,
  system: string,
  payload: unknown,
  lookIds: readonly string[]
) {
  return {
    model,
    messages: [
      {
        role: 'system',
        content:
          system +
          '\nReturn exactly one JSON object with only rankedLookIds, an array of ALL ' +
          lookIds.length +
          ' supplied IDs in best-first order. Each supplied ID must occur exactly once: never repeat, omit, or invent an ID. Copy IDs literally. No product IDs. Required ID set: ' +
          JSON.stringify(lookIds),
      },
      { role: 'user', content: JSON.stringify(payload) },
    ],
    temperature: 0.1,
    max_tokens: 700,
    stream: false,
    response_format: { type: 'json_object' },
    ...(model.includes('nemotron') ? { chat_template_kwargs: { enable_thinking: false } } : {}),
  };
}
export async function rankNvidiaLooks(
  key: string,
  model: string,
  system: string,
  payload: unknown,
  lookIds: readonly string[],
  fetcher: typeof fetch = fetch
): Promise<{ ids: string[] | null; attempt: RankingStatus }> {
  const controller = new AbortController();
  let timedOut = false;
  let timer: ReturnType<typeof setTimeout>;
  const deadline = new Promise<never>((_, reject) => {
    timer = setTimeout(() => {
      timedOut = true;
      controller.abort();
      reject(Error('ranking_timeout'));
    }, 12000);
  });
  const bounded = <T>(p: Promise<T>) => Promise.race([p, deadline]);
  try {
    const response = await bounded(
      fetcher('https://integrate.api.nvidia.com/v1/chat/completions', {
        method: 'POST',
        headers: { Authorization: `Bearer ${key}`, 'Content-Type': 'application/json' },
        body: JSON.stringify(nvidiaRankingBody(model, system, payload, lookIds)),
        signal: controller.signal,
      })
    );
    if (!response.ok) {
      await response.body?.cancel();
      return { ids: null, attempt: { provider: 'nvidia', model, status: String(response.status) } };
    }
    const data = await bounded(response.json());
    const choice = data.choices?.[0];
    const content = typeof choice?.message?.content === 'string' ? choice.message.content : '';
    const result = repairLookRanking(content, lookIds);
    return {
      ids: result.ids,
      attempt: {
        provider: 'nvidia',
        model,
        status: result.status,
        ...('expected' in result
          ? {
              expected: result.expected,
              received: result.received,
              duplicates: result.duplicates,
              unknown: result.unknown,
            }
          : {}),
        ...('repaired' in result && result.repaired
          ? {
              repaired: true as const,
              droppedUnknown: result.droppedUnknown,
              filledMissing: result.filledMissing,
            }
          : {}),
        finishReason: ['stop', 'length', 'content_filter'].includes(choice?.finish_reason)
          ? choice.finish_reason
          : 'unknown',
      },
    };
  } catch {
    return {
      ids: null,
      attempt: {
        provider: 'nvidia',
        model,
        status: timedOut ? 'timeout' : 'network_or_response_error',
      },
    };
  } finally {
    clearTimeout(timer!);
  }
}

function buildRankingMessages(system: string, payload: unknown, lookIds: readonly string[]) {
  return [
    {
      role: 'system',
      content:
        system +
        '\nReturn exactly one JSON object with only rankedLookIds, an array of ALL ' +
        lookIds.length +
        ' supplied IDs in best-first order. Each supplied ID must occur exactly once: never repeat, omit, or invent an ID. Copy IDs literally. No product IDs. Required ID set: ' +
        JSON.stringify(lookIds),
    },
    { role: 'user', content: JSON.stringify(payload) },
  ];
}

function extractChatContent(envelope: any): string {
  const extract = (node: any): string => {
    const content = node?.choices?.[0]?.message?.content;
    if (typeof content === 'string') return content;
    if (Array.isArray(content)) {
      return content
        .map((part: any) =>
          typeof part === 'string' ? part : typeof part?.text === 'string' ? part.text : ''
        )
        .join('\n')
        .trim();
    }
    return '';
  };
  let content = extract(envelope);
  if (!content && envelope?.result) {
    content = extract(envelope.result);
  }
  if (!content && typeof envelope?.result?.response === 'string') {
    content = envelope.result.response.trim();
  }
  if (!content && envelope?.result?.response && typeof envelope.result.response === 'object') {
    content = JSON.stringify(envelope.result.response);
  }
  return content;
}

function buildRankingAttempt(
  provider: RankingProvider,
  model: string,
  content: string,
  lookIds: readonly string[],
  finishReasonRaw?: unknown
): { ids: string[] | null; attempt: RankingStatus } {
  const result = repairLookRanking(content, lookIds);
  return {
    ids: result.ids,
    attempt: {
      provider,
      model,
      status: result.status,
      ...('expected' in result
        ? {
            expected: result.expected,
            received: result.received,
            duplicates: result.duplicates,
            unknown: result.unknown,
          }
        : {}),
      ...('repaired' in result && result.repaired
        ? {
            repaired: true as const,
            droppedUnknown: result.droppedUnknown,
            filledMissing: result.filledMissing,
          }
        : {}),
      finishReason:
        typeof finishReasonRaw === 'string' &&
        ['stop', 'length', 'content_filter'].includes(finishReasonRaw)
          ? finishReasonRaw
          : 'unknown',
    },
  };
}

/**
 * Cloudflare Workers AI proxy look ranker matching `ai-process`'s
 * `cloudflare_ai_proxy_url` + `x-proxy-secret` contract with bounded 10s timeout.
 */
export async function rankCloudflareLooks(
  proxyUrl: string,
  proxySecret: string,
  system: string,
  payload: unknown,
  lookIds: readonly string[],
  fetcher: typeof fetch = fetch,
  model: string = DEFAULT_CLOUDFLARE_RANKING_MODEL
): Promise<{ ids: string[] | null; attempt: RankingStatus }> {
  const cleanUrl = (proxyUrl || '').trim().replace(/\/+$/, '');
  if (!cleanUrl.startsWith('https://') || !(proxySecret || '').trim()) {
    return { ids: null, attempt: { provider: 'cloudflare', model, status: 'unconfigured' } };
  }
  const controller = new AbortController();
  let timedOut = false;
  let timer: ReturnType<typeof setTimeout>;
  const deadline = new Promise<never>((_, reject) => {
    timer = setTimeout(() => {
      timedOut = true;
      controller.abort();
      reject(Error('ranking_timeout'));
    }, 10000);
  });
  const bounded = <T>(p: Promise<T>) => Promise.race([p, deadline]);
  try {
    const response = await bounded(
      fetcher(`${cleanUrl}/`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Accept: 'application/json',
          'x-proxy-secret': proxySecret.trim(),
        },
        body: JSON.stringify({
          model,
          messages: buildRankingMessages(system, payload, lookIds),
          max_tokens: 700,
          temperature: 0.1,
        }),
        signal: controller.signal,
      })
    );
    if (!response.ok) {
      await response.body?.cancel?.();
      return {
        ids: null,
        attempt: { provider: 'cloudflare', model, status: String(response.status) },
      };
    }
    const text = await bounded(response.text());
    let data: any = {};
    try {
      data = JSON.parse(text);
    } catch {
      return { ids: null, attempt: { provider: 'cloudflare', model, status: 'invalid_json' } };
    }
    const content = extractChatContent(data);
    const finishReason = data?.choices?.[0]?.finish_reason ?? data?.result?.choices?.[0]?.finish_reason;
    return buildRankingAttempt('cloudflare', model, content, lookIds, finishReason);
  } catch {
    return {
      ids: null,
      attempt: {
        provider: 'cloudflare',
        model,
        status: timedOut ? 'timeout' : 'network_or_response_error',
      },
    };
  } finally {
    clearTimeout(timer!);
  }
}

export async function rankOpenRouterLooks(
  openrouterKey: string,
  system: string,
  payload: unknown,
  lookIds: readonly string[],
  fetcher: typeof fetch = fetch,
  model: string = DEFAULT_OPENROUTER_RANKING_MODEL
): Promise<{ ids: string[] | null; attempt: RankingStatus }> {
  const key = (openrouterKey || '').trim();
  if (!key) {
    return { ids: null, attempt: { provider: 'openrouter', model, status: 'unconfigured' } };
  }
  const controller = new AbortController();
  let timedOut = false;
  let timer: ReturnType<typeof setTimeout>;
  const deadline = new Promise<never>((_, reject) => {
    timer = setTimeout(() => {
      timedOut = true;
      controller.abort();
      reject(Error('ranking_timeout'));
    }, 10000);
  });
  const bounded = <T>(p: Promise<T>) => Promise.race([p, deadline]);
  try {
    const response = await bounded(
      fetcher('https://openrouter.ai/api/v1/chat/completions', {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${key}`,
          'Content-Type': 'application/json',
          Accept: 'application/json',
          'HTTP-Referer': 'https://aiwardrobe.app',
          'X-Title': 'AIWardrobe-generate-outfits',
        },
        body: JSON.stringify({
          model,
          messages: buildRankingMessages(system, payload, lookIds),
          temperature: 0.1,
          max_tokens: 700,
          response_format: { type: 'json_object' },
        }),
        signal: controller.signal,
      })
    );
    if (!response.ok) {
      await response.body?.cancel?.();
      return {
        ids: null,
        attempt: { provider: 'openrouter', model, status: String(response.status) },
      };
    }
    const data = await bounded(response.json());
    const content = extractChatContent(data);
    return buildRankingAttempt(
      'openrouter',
      model,
      content,
      lookIds,
      data?.choices?.[0]?.finish_reason
    );
  } catch {
    return {
      ids: null,
      attempt: {
        provider: 'openrouter',
        model,
        status: timedOut ? 'timeout' : 'network_or_response_error',
      },
    };
  } finally {
    clearTimeout(timer!);
  }
}

export interface FallbackRankingInput {
  nvidiaKey?: string | null;
  nvidiaModel?: string | null;
  cloudflareProxyUrl?: string | null;
  cloudflareProxySecret?: string | null;
  cloudflareModel?: string | null;
  openrouterKey?: string | null;
  openrouterModel?: string | null;
  system: string;
  payload: unknown;
  lookIds: readonly string[];
  fetcher?: typeof fetch;
}

export interface FallbackRankingResult {
  ids: string[] | null;
  provider: RankingProvider | null;
  model: string | null;
  attempts: RankingStatus[];
  winningAttempt: RankingStatus | null;
}

function shouldTrySecondaryNvidia(status: string): boolean {
  // Retry on secondary NVIDIA model for model-retired (404/410), server 5xx, or model timeout.
  // Skip same-host NVIDIA retry on host-level network failures (go straight to Cloudflare/OpenRouter),
  // account-wide 429 rate limits, or format/contract refusals.
  return (
    status === '404' ||
    status === '410' ||
    status === 'timeout' ||
    /^5\d\d$/.test(status)
  );
}

/**
 * Multi-provider look ranking failover chain:
 *   1. Primary NVIDIA (auto-upgrading retired models to DEFAULT_NVIDIA_RANKING_MODEL)
 *   2. Secondary NVIDIA (`nvidia/nemotron-3.5-super-vl-120b-a12b`) on model/5xx/timeout outage
 *   3. Cloudflare Workers AI proxy (`cloudflare_ai_proxy_url` + `x-proxy-secret`)
 *   4. OpenRouter (`google/gemini-2.5-flash-lite`)
 *   5. Clean `null` so `generate-outfits` falls back deterministically to `plan.seed`.
 */
export async function rankLooksWithFallback({
  nvidiaKey,
  nvidiaModel,
  cloudflareProxyUrl,
  cloudflareProxySecret,
  cloudflareModel,
  openrouterKey,
  openrouterModel,
  system,
  payload,
  lookIds,
  fetcher = fetch,
}: FallbackRankingInput): Promise<FallbackRankingResult> {
  const attempts: RankingStatus[] = [];
  const cleanNvidiaKey = (nvidiaKey || '').trim();
  const cleanCfUrl = (cloudflareProxyUrl || '').trim();
  const cleanCfSecret = (cloudflareProxySecret || '').trim();
  const cleanOpenRouterKey = (openrouterKey || '').trim();

  if (cleanNvidiaKey) {
    const primaryModel = resolveNvidiaRankingModel(nvidiaModel);
    const primary = await rankNvidiaLooks(
      cleanNvidiaKey,
      primaryModel,
      system,
      payload,
      lookIds,
      fetcher
    );
    attempts.push(primary.attempt);
    if (primary.ids) {
      return {
        ids: primary.ids,
        provider: 'nvidia',
        model: primaryModel,
        attempts,
        winningAttempt: primary.attempt,
      };
    }

    if (shouldTrySecondaryNvidia(primary.attempt.status)) {
      const secondaryModels = NVIDIA_FALLBACK_RANKING_MODELS.filter((m) => m !== primaryModel);
      for (const secondaryModel of secondaryModels) {
        const secondary = await rankNvidiaLooks(
          cleanNvidiaKey,
          secondaryModel,
          system,
          payload,
          lookIds,
          fetcher
        );
        attempts.push(secondary.attempt);
        if (secondary.ids) {
          return {
            ids: secondary.ids,
            provider: 'nvidia',
            model: secondaryModel,
            attempts,
            winningAttempt: secondary.attempt,
          };
        }
      }
    }
  }

  if (cleanCfUrl.startsWith('https://') && cleanCfSecret.length >= 8) {
    const cfModel = (cloudflareModel || '').trim() || DEFAULT_CLOUDFLARE_RANKING_MODEL;
    const cf = await rankCloudflareLooks(
      cleanCfUrl,
      cleanCfSecret,
      system,
      payload,
      lookIds,
      fetcher,
      cfModel
    );
    attempts.push(cf.attempt);
    if (cf.ids) {
      return {
        ids: cf.ids,
        provider: 'cloudflare',
        model: cfModel,
        attempts,
        winningAttempt: cf.attempt,
      };
    }
  }

  if (cleanOpenRouterKey.length >= 8) {
    const orModel = (openrouterModel || '').trim() || DEFAULT_OPENROUTER_RANKING_MODEL;
    const or = await rankOpenRouterLooks(
      cleanOpenRouterKey,
      system,
      payload,
      lookIds,
      fetcher,
      orModel
    );
    attempts.push(or.attempt);
    if (or.ids) {
      return {
        ids: or.ids,
        provider: 'openrouter',
        model: orModel,
        attempts,
        winningAttempt: or.attempt,
      };
    }
  }

  return { ids: null, provider: null, model: null, attempts, winningAttempt: null };
}
