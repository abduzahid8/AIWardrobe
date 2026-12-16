import { sha256Hex } from "./crypto";
import { InputError } from "./ssrf";
import type { GarmentCategory, RequestedGarment, ResolvedGarment } from "./garments";

export const BUCKET_ID_RE = /^[mf]_h[0-2]_sh[0-2]_wt[0-2]_b[0-3]$/;
export const RENDER_ID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;
export const MODEL_VERSION = "fashn-vton-1.5@b56146615d758bcdfa0af3083b567c459ac8cde5";

export interface TryOnInput {
  requestId: string;
  mannequinBucketId: string;
  photoProcessingConsent: true;
  numTimesteps: number;
  garments: RequestedGarment[];
}

export function parseTryOnInput(value: unknown): TryOnInput {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    throw new InputError("JSON request body must be an object");
  }
  const body = value as Record<string, unknown>;
  if (typeof body.requestId !== "string" || !RENDER_ID_RE.test(body.requestId)) {
    throw new InputError("requestId must be a UUID");
  }
  if (typeof body.mannequinBucketId !== "string" || !BUCKET_ID_RE.test(body.mannequinBucketId)) {
    throw new InputError("mannequinBucketId is invalid");
  }
  if (body.photoProcessingConsent !== true) {
    throw new InputError("Explicit photoProcessingConsent is required");
  }
  const steps = body.numTimesteps === undefined ? 20 : body.numTimesteps;
  if (typeof steps !== "number" || !Number.isInteger(steps) || steps < 16 || steps > 20) {
    throw new InputError("numTimesteps must be an integer from 16 to 20");
  }
  if (!Array.isArray(body.garments) || body.garments.length < 1 || body.garments.length > 2) {
    throw new InputError("garments must contain one or two items");
  }
  const garments: RequestedGarment[] = [];
  const categories = new Set<GarmentCategory>();
  for (const raw of body.garments) {
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
      throw new InputError("Each garment must be an object");
    }
    const item = raw as Record<string, unknown>;
    const category = item.category;
    if (category !== "bottoms" && category !== "tops" && category !== "one-pieces") {
      throw new InputError("Only bottoms, tops, and one-pieces are supported");
    }
    if (categories.has(category)) throw new InputError("Only one garment per category is supported");
    categories.add(category);
    if (item.garmentPhotoType !== undefined && item.garmentPhotoType !== "flat-lay") {
      throw new InputError("garmentPhotoType must be flat-lay");
    }
    if (typeof item.id !== "string" || !/^[a-zA-Z0-9._-]{1,128}$/.test(item.id)) {
      throw new InputError("Each garment must have a valid id");
    }
    if (typeof item.imageUrl !== "string" || item.imageUrl.length > 4096) {
      throw new InputError("Each garment must have an HTTPS imageUrl");
    }
    const source = item.source === undefined ? "user" : item.source;
    if (source !== "user" && source !== "catalog") {
      throw new InputError("Garment source must be user or catalog");
    }
    garments.push({
      id: item.id,
      category,
      source,
      imageUrl: item.imageUrl,
    });
  }
  if (categories.has("one-pieces") && categories.size !== 1) {
    throw new InputError("one-pieces cannot be combined with tops or bottoms");
  }
  garments.sort((a, b) => categoryOrder(a.category) - categoryOrder(b.category));
  return {
    requestId: body.requestId,
    mannequinBucketId: body.mannequinBucketId,
    photoProcessingConsent: true,
    numTimesteps: steps,
    garments,
  };
}

function categoryOrder(category: GarmentCategory): number {
  return category === "bottoms" || category === "one-pieces" ? 0 : 1;
}

export async function cacheKeyFor(
  bucketId: string,
  numTimesteps: number,
  garments: ResolvedGarment[],
): Promise<string> {
  const canonical = JSON.stringify({
    model: MODEL_VERSION,
    bucketId,
    numTimesteps,
    garments: garments.map(({ category, sha256 }) => ({ category, sha256 })),
  });
  return sha256Hex(canonical);
}

export async function readR2Object(
  bucket: R2Bucket,
  key: string,
  maxBytes: number,
): Promise<Uint8Array> {
  const object = await bucket.get(key);
  if (!object) throw new InputError("Required mannequin bank asset is missing", 404, "MANNEQUIN_ASSET_MISSING");
  if (object.size > maxBytes) throw new InputError("Mannequin bank asset exceeds size limit", 413, "BANK_ASSET_TOO_LARGE");
  return new Uint8Array(await object.arrayBuffer());
}

export function cacheObjectKey(
  visibility: "catalog" | "private",
  bucketId: string,
  hash: string,
  userId: string,
): string {
  return visibility === "catalog"
    ? `tryon-cache/catalog/v1/${bucketId}/${hash}.webp`
    : `tryon-cache/private/v1/${userId}/${bucketId}/${hash}.webp`;
}

export function resultUrl(requestUrl: string, visibility: "catalog" | "private", bucketId: string, hash: string): string {
  return new URL(`/v1/tryon/results/${visibility}/${bucketId}/${hash}.webp`, requestUrl).toString();
}

export async function readCachedRender(
  bucket: R2Bucket,
  key: string,
): Promise<{ telemetry: Record<string, unknown> } | null> {
  const object = await bucket.head(key);
  if (!object) return null;
  let telemetry: Record<string, unknown> = {};
  try {
    telemetry = JSON.parse(object.customMetadata?.telemetry || "{}") as Record<string, unknown>;
  } catch {
    telemetry = {};
  }
  return { telemetry };
}
