import { sha256Hex } from "./crypto";
import { InputError, validateGarmentUrl, allowedGarmentHosts } from "./ssrf";

const MAX_GARMENT_BYTES = 8 * 1024 * 1024;
const APPROVED_CATALOG_PREFIX = "catalog-tryon/approved/v1/";

export type GarmentCategory = "bottoms" | "tops" | "one-pieces";

export interface RequestedGarment {
  id: string;
  category: GarmentCategory;
  source: "catalog" | "user";
  imageUrl: string;
}

export interface ResolvedGarment extends RequestedGarment {
  imageBytes: Uint8Array;
  sha256: string;
}

interface CatalogApproval {
  skuId?: unknown;
  category?: unknown;
  publicInferenceAllowed?: unknown;
  rightsBasis?: unknown;
  imageUrl?: unknown;
  sourceImageSha256?: unknown;
}

async function readBounded(response: Response, maxBytes: number): Promise<Uint8Array> {
  const declared = Number(response.headers.get("content-length"));
  if (Number.isFinite(declared) && declared > maxBytes) {
    throw new InputError("Garment image exceeds the 8 MiB limit", 413, "GARMENT_TOO_LARGE");
  }
  if (!response.body) throw new InputError("Garment image response is empty");
  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  let total = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    total += value.byteLength;
    if (total > maxBytes) {
      await reader.cancel();
      throw new InputError("Garment image exceeds the 8 MiB limit", 413, "GARMENT_TOO_LARGE");
    }
    chunks.push(value);
  }
  if (!total) throw new InputError("Garment image response is empty");
  const output = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    output.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return output;
}

function isSupportedImage(bytes: Uint8Array): boolean {
  const startsWith = (...values: number[]) => values.every((value, index) => bytes[index] === value);
  const isPng = startsWith(0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a);
  const isJpeg = startsWith(0xff, 0xd8, 0xff);
  const isWebp =
    bytes.length >= 12 &&
    String.fromCharCode(...bytes.subarray(0, 4)) === "RIFF" &&
    String.fromCharCode(...bytes.subarray(8, 12)) === "WEBP";
  return isPng || isJpeg || isWebp;
}

async function validateCatalogApproval(
  env: Env,
  garment: RequestedGarment,
  imageUrl: URL,
  digest: string,
): Promise<void> {
  const key = `${APPROVED_CATALOG_PREFIX}${encodeURIComponent(garment.id)}.json`;
  const object = await env.MANNEQUIN_BANK.get(key);
  if (!object || object.size > 64 * 1024) {
    throw new InputError("Catalog item does not have a verified inference-rights record", 403, "CATALOG_RIGHTS_UNVERIFIED");
  }
  let approval: CatalogApproval;
  try {
    approval = JSON.parse(await object.text()) as CatalogApproval;
  } catch {
    throw new InputError("Catalog inference-rights record is invalid", 403, "CATALOG_RIGHTS_UNVERIFIED");
  }
  let approvedUrl: URL;
  try {
    approvedUrl = new URL(String(approval.imageUrl || ""));
  } catch {
    throw new InputError("Catalog inference-rights record is invalid", 403, "CATALOG_RIGHTS_UNVERIFIED");
  }
  if (
    approval.skuId !== garment.id ||
    approval.category !== garment.category ||
    approval.publicInferenceAllowed !== true ||
    typeof approval.rightsBasis !== "string" ||
    !approval.rightsBasis.trim() ||
    approvedUrl.origin !== imageUrl.origin ||
    approvedUrl.pathname !== imageUrl.pathname ||
    typeof approval.sourceImageSha256 !== "string" ||
    approval.sourceImageSha256.toLowerCase() !== digest
  ) {
    throw new InputError("Catalog item is not verified for public inference and caching", 403, "CATALOG_RIGHTS_UNVERIFIED");
  }
}

export async function resolveGarments(
  requested: RequestedGarment[],
  env: Env,
  fetcher: typeof fetch = fetch,
): Promise<ResolvedGarment[]> {
  const hosts = allowedGarmentHosts(env.SUPABASE_URL, env.GARMENT_URL_HOST_ALLOWLIST);
  const resolved: ResolvedGarment[] = [];
  for (const garment of requested) {
    const url = validateGarmentUrl(garment.imageUrl, hosts);
    let response: Response;
    try {
      response = await fetcher(url, {
        method: "GET",
        headers: { accept: "image/png,image/jpeg,image/webp" },
        redirect: "manual",
      });
    } catch {
      throw new InputError("Garment image could not be fetched", 400, "GARMENT_FETCH_FAILED");
    }
    if (!response.ok || response.status >= 300) {
      throw new InputError("Garment image could not be fetched", 400, "GARMENT_FETCH_FAILED");
    }
    const contentType = response.headers.get("content-type")?.split(";")[0].trim().toLowerCase();
    if (!["image/png", "image/jpeg", "image/webp"].includes(contentType || "")) {
      throw new InputError("Garment URL did not return a supported image", 415, "GARMENT_TYPE_UNSUPPORTED");
    }
    const imageBytes = await readBounded(response, MAX_GARMENT_BYTES);
    if (!isSupportedImage(imageBytes)) {
      throw new InputError("Garment URL did not return a valid image", 415, "GARMENT_TYPE_UNSUPPORTED");
    }
    const digest = await sha256Hex(imageBytes);
    if (garment.source === "catalog") {
      await validateCatalogApproval(env, garment, url, digest);
    }
    resolved.push({ ...garment, imageBytes, sha256: digest });
  }
  return resolved;
}
