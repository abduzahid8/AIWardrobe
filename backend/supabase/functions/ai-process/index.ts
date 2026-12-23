import { enforceRateLimit } from '../_shared/rateLimit.ts'
import { serve } from 'https://deno.land/std@0.168.0/http/server.ts'
import { createClient } from 'https://esm.sh/@supabase/supabase-js@2'
// @ts-types="npm:@types/pngjs@6.0.5"
import { PNG } from 'npm:pngjs@7.0.0'
import jpeg from 'npm:jpeg-js@0.4.4'
import { Buffer } from 'node:buffer'

const corsHeaders = {
  'Access-Control-Allow-Origin': '*',
  'Access-Control-Allow-Headers': 'authorization, x-client-info, apikey, content-type',
}

// NVIDIA NIM API endpoint (correct base URL from build.nvidia.com)
const NVIDIA_API_URL = 'https://integrate.api.nvidia.com/v1/chat/completions'
const OPENROUTER_API_URL = 'https://openrouter.ai/api/v1/chat/completions'
const OPENROUTER_VISION_MODEL = 'qwen/qwen4-35b-a3b'
const OPENROUTER_FALLBACK_VISION_MODELS = [
  'qwen/qwen4-35b-a3b',
  'google/gemini-2.5-flash-lite',
  'google/gemini-3-flash-preview',
  'google/gemma-4-31b-it:free',
]
const CLOUDFLARE_VISION_MODELS = [
  '@cf/mistralai/mistral-small-3.1-24b-instruct',
  '@cf/meta/llama-4-scout-17b-16e-instruct',
  '@cf/google/gemma-4-26b-a4b-it',
]
const OPENAI_API_URL = 'https://api.openai.com/v1/chat/completions'
const OPENAI_VISION_MODEL = 'gpt-4.1-mini'
const GEMINI_VISION_MODEL = 'gemini-2.5-flash'
const NVIDIA_FALLBACK_VISION_MODELS = ['qwen/qwen4-35b-a3b']
const NVIDIA_GROUNDING_DINO_URL = 'https://ai.api.nvidia.com/v1/cv/nvidia/nv-grounding-dino'
const NVIDIA_STATUS_URL = 'https://ai.api.nvidia.com/v1/status'

const ALLOWED_OPERATIONS = new Set([
  'classify',
  'classify_frames',
  'digitize_wardrobe_frames',
  'describe',
  'all',
  'studio_photo',
  'remove_bg',
  'enhance_photo',
])
const MAX_IMAGE_BYTES = 10 * 1024 * 1024
const MAX_MULTI_GARMENT_BATCH_BYTES = 24 * 1024 * 1024
const MAX_MULTI_GARMENT_CROP_EDGE = 640
const MAX_BATCH_CROP_CPU_MS = 2_500
const MAX_PROVIDER_OUTPUT_BYTES = 20 * 1024 * 1024
const MAX_ENHANCE_PIXELS = 25_000_000
const MAX_POSTPROCESS_PIXELS = 4_500_000
const ENHANCE_TOTAL_BUDGET_MS = 82_000
const ENHANCE_GEMINI_TIMEOUT_MS = 30_000
const ENHANCE_VERCEL_TIMEOUT_MS = 25_000
const MAX_VERCEL_BODY_BYTES = 4_200_000
const ENHANCE_REPLICATE_TIMEOUT_MS = 27_000
const VISION_TOTAL_BUDGET_MS = 45_000
const VISION_CLOUDFLARE_TIMEOUT_MS = 14_000
const VISION_NVIDIA_PRIMARY_TIMEOUT_MS = 15_000
const VISION_FALLBACK_TIMEOUT_MS = 12_000
const ENHANCE_REPLICATE_POLL_DELAY_MS = 750
const ENHANCE_REPLICATE_MAX_POLLS = 6
const REPLICATE_DOWNLOAD_TIMEOUT_MS = 15_000
const PNG_SIGNATURE = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]
const GEMINI_FALLBACK_MODELS = [
  'gemini-2.5-flash-image',
  'gemini-3.1-flash-image-preview',
  'gemini-3.1-flash-lite-image',
  'gemini-3.1-flash-image',
]

type RgbColor = {
  r: number
  g: number
  b: number
  brightness: number
}

type DetectionBox = {
  x: number
  y: number
  width: number
  height: number
  confidence: number
  phrase: string
}

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value))
}

function stripDataUri(value: string): string {
  return value.startsWith('data:') ? (value.split(',')[1] ?? value) : value
}

function getMimeTypeFromDataUri(value: string): string {
  const match = value.match(/^data:([^;]+);base64,/)
  return match?.[1] ?? 'image/jpeg'
}

function normalizeMimeType(value: string): 'image/png' | 'image/jpeg' {
  const mime = getMimeTypeFromDataUri(value).toLowerCase()
  return mime.includes('png') ? 'image/png' : 'image/jpeg'
}

function base64ToBytes(value: string): Uint8Array {
  const buf = Buffer.from(stripDataUri(value), 'base64')
  return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength)
}

function bytesToBase64(bytes: Uint8Array): string {
  return Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString('base64')
}

type DecodedImage = {
  width: number
  height: number
  data: Uint8ClampedArray
  mime: 'image/png' | 'image/jpeg'
}

function decodeImageDataUrl(image: string, options: { maxPixels?: number } = {}): DecodedImage {
  const bytes = base64ToBytes(image)
  const header = inspectInputRasterHeader(bytes)
  const maxPixels = options.maxPixels ?? MAX_ENHANCE_PIXELS
  if (header && header.width * header.height > maxPixels) {
    throw new Error(`Image exceeds safe pixel budget (${header.width}x${header.height})`)
  }
  const isPngMagic =
    bytes.length >= 8 &&
    bytes[0] === 0x89 &&
    bytes[1] === 0x50 &&
    bytes[2] === 0x4e &&
    bytes[3] === 0x47
  const mime = isPngMagic ? 'image/png' : normalizeMimeType(image)

  if (mime === 'image/png') {
    const png = PNG.sync.read(Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength))
    if (!png?.width || !png?.height || png.width * png.height > maxPixels) {
      throw new Error('Decoded PNG exceeds safe pixel budget')
    }
    return {
      width: png.width,
      height: png.height,
      data: new Uint8ClampedArray(png.data.buffer, png.data.byteOffset, png.data.byteLength),
      mime,
    }
  }

  const decoded = jpeg.decode(bytes, {
    useTArray: true,
    tolerantDecoding: true,
    maxResolutionInMP: Math.max(1, Math.ceil(maxPixels / 1_000_000)),
    maxMemoryUsageInMB: 128,
  })
  if (!decoded?.width || !decoded?.height || decoded.width * decoded.height > maxPixels) {
    throw new Error('Decoded JPEG exceeds safe pixel budget')
  }
  return {
    width: decoded.width,
    height: decoded.height,
    data: new Uint8ClampedArray(decoded.data.buffer, decoded.data.byteOffset, decoded.data.byteLength),
    mime,
  }
}

function encodePngDataUrl(width: number, height: number, data: Uint8ClampedArray): string {
  const png = new PNG({ width, height })
  png.data = Buffer.from(data)
  const encoded = PNG.sync.write(png)
  return `data:image/png;base64,${bytesToBase64(encoded)}`
}

function getBrightness(r: number, g: number, b: number): number {
  return 0.299 * r + 0.587 * g + 0.114 * b
}

function colorDistance(r: number, g: number, b: number, bg: RgbColor): number {
  const dr = r - bg.r
  const dg = g - bg.g
  const db = b - bg.b
  return Math.sqrt(dr * dr + dg * dg + db * db)
}

function median(values: number[]): number {
  if (values.length === 0) return 255
  const sorted = [...values].sort((a, b) => a - b)
  const mid = Math.floor(sorted.length / 2)
  return sorted.length % 2 === 1
    ? sorted[mid]
    : Math.round((sorted[mid - 1] + sorted[mid]) / 2)
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms))
}

const CANONICAL_CATEGORIES = [
  't-shirt',
  'shirt',
  'blouse',
  'sweater',
  'hoodie',
  'jacket',
  'coat',
  'cardigan',
  'dress',
  'skirt',
  'pants',
  'trousers',
  'jeans',
  'shorts',
  'shoes',
  'sneakers',
  'boots',
  'sandals',
  'bag',
  'hat',
  'scarf',
  'belt',
  'clothing',
] as const

const CANONICAL_STYLES = [
  'casual',
  'formal',
  'sport',
  'semi_classic',
  'elegant',
  'minimalist',
  'other',
] as const

const CANONICAL_COLORS = [
  'black',
  'white',
  'grey',
  'beige',
  'cream',
  'brown',
  'red',
  'pink',
  'orange',
  'yellow',
  'green',
  'teal',
  'blue',
  'navy',
  'purple',
  'multicolor',
] as const

const CANONICAL_COLOR_HEX: Record<string, string> = {
  black: '#1A1A1A',
  white: '#FFFFFF',
  grey: '#808080',
  beige: '#D4C4A8',
  cream: '#F5F5DC',
  brown: '#8B4513',
  red: '#C62828',
  pink: '#E91E63',
  orange: '#EF6C00',
  yellow: '#FBC02D',
  green: '#2E7D32',
  teal: '#008080',
  blue: '#1E88E5',
  navy: '#1B2A4A',
  purple: '#7B1FA2',
  multicolor: '#808080',
}

const CANONICAL_SECTIONS = [
  'tops',
  'bottoms',
  'dresses',
  'outerwear',
  'shoes',
  'accessories',
] as const

const CANONICAL_PATTERNS = [
  'solid',
  'striped',
  'checkered',
  'plaid',
  'printed',
  'textured',
] as const

const MULTI_GARMENT_CATEGORY_ALIASES: Record<string, string> = {
  tee: 't-shirt',
  tshirt: 't-shirt',
  't shirt': 't-shirt',
  't-shirt': 't-shirt',
  'polo shirt': 'shirt',
  polo: 'shirt',
  'dress shirt': 'shirt',
  'button-down': 'shirt',
  'button down': 'shirt',
  oxford: 'shirt',
  top: 'top',
  tank: 'top',
  'tank top': 'top',
  camisole: 'top',
  knit: 'sweater',
  knitwear: 'sweater',
  pullover: 'sweater',
  jumper: 'sweater',
  turtleneck: 'sweater',
  sweatshirt: 'hoodie',
  blazer: 'blazer',
  'suit jacket': 'blazer',
  'sport coat': 'blazer',
  vest: 'vest',
  gilet: 'vest',
  parka: 'coat',
  trench: 'coat',
  overcoat: 'coat',
  bomber: 'jacket',
  windbreaker: 'jacket',
  overshirt: 'jacket',
  chinos: 'pants',
  chino: 'pants',
  slacks: 'pants',
  trouser: 'trousers',
  jean: 'jeans',
  short: 'shorts',
  jumpsuit: 'dress',
  romper: 'dress',
  gown: 'dress',
  shoe: 'shoes',
  sneaker: 'sneakers',
  trainer: 'sneakers',
  trainers: 'sneakers',
  boot: 'boots',
  sandal: 'sandals',
  loafer: 'shoes',
  loafers: 'shoes',
  heel: 'shoes',
  heels: 'shoes',
  flats: 'shoes',
  handbag: 'bag',
  backpack: 'bag',
  tote: 'bag',
  purse: 'bag',
  cap: 'hat',
  beanie: 'hat',
  sunglasses: 'accessories',
  glasses: 'accessories',
  watch: 'accessories',
  tie: 'accessories',
  necktie: 'accessories',
  jewelry: 'accessories',
  accessory: 'accessories',
}

const NON_GARMENT_OBJECT_RE =
  /\b(hanger|hangers|closet\s*rod|shelf|shelves|mannequin|price\s*tag|ui\s*badge)\b|^wall$|^door$|^rod$|^background$/i

type MultiGarmentBBox = [number, number, number, number]

type DetectedMultiGarmentItem = {
  category: string
  section: string
  specificType: string
  color: string
  colorHex: string
  pattern: string
  material: string | null
  style: string
  description: string
  confidence: number
  bbox: MultiGarmentBBox
}

function jsonResponse(payload: unknown, status = 200): Response {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { ...corsHeaders, 'Content-Type': 'application/json' },
  })
}

function extractBase64FromImageInput(
  image: string,
): { rawBase64: string; declaredMime: string | null } | null {
  const trimmed = image.trim()
  if (!trimmed) return null

  let rawPayload = trimmed
  let declaredMime: string | null = null

  if (trimmed.startsWith('data:')) {
    const match = trimmed.match(/^data:([^;,]+);base64,([\s\S]+)$/)
    if (!match) return null
    declaredMime = match[1].trim().toLowerCase()
    if (
      !['image/jpeg', 'image/jpg', 'image/png', 'application/octet-stream'].includes(declaredMime)
    ) {
      return null
    }
    rawPayload = match[2]
  }

  const clean = rawPayload.replace(/\s+/g, '')
  if (!clean || clean.length % 4 === 1 || !/^[A-Za-z0-9+/]*={0,2}$/.test(clean)) {
    return null
  }

  return { rawBase64: clean, declaredMime }
}

function estimateBase64ByteLength(cleanBase64: string): number {
  const padding = cleanBase64.endsWith('==') ? 2 : cleanBase64.endsWith('=') ? 1 : 0
  return Math.floor((cleanBase64.length * 3) / 4) - padding
}

type RasterHeaderInfo = {
  mime: 'image/png' | 'image/jpeg'
  width: number
  height: number
}

type ProviderImageHeaderInfo = {
  mime: 'image/png' | 'image/jpeg' | 'image/webp'
  width: number
  height: number
}

/**
 * Inspects a PNG IHDR header without decompressing image pixels.
 */
function inspectPngHeader(
  bytes: Uint8Array,
  options: { rejectInterlacedPng: boolean },
): { mime: 'image/png'; width: number; height: number } | null {
  if (
    bytes.length < 33 ||
    !PNG_SIGNATURE.every((signatureByte, idx) => bytes[idx] === signatureByte)
  ) {
    return null
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  const ihdrLength = view.getUint32(8, false)
  if (
    ihdrLength !== 13 ||
    bytes[12] !== 0x49 ||
    bytes[13] !== 0x48 ||
    bytes[14] !== 0x44 ||
    bytes[15] !== 0x52
  ) {
    return null
  }
  const width = view.getUint32(16, false)
  const height = view.getUint32(20, false)
  if (!width || !height || width * height > MAX_ENHANCE_PIXELS) {
    return null
  }
  const interlace = bytes[28]
  if (options.rejectInterlacedPng ? interlace !== 0 : interlace !== 0 && interlace !== 1) {
    return null
  }
  return { mime: 'image/png', width, height }
}

/**
 * Scans JPEG marker segments up to SOF without decoding entropy pixel data.
 */
function inspectJpegHeader(
  bytes: Uint8Array,
): { mime: 'image/jpeg'; width: number; height: number } | null {
  if (bytes.length < 4 || bytes[0] !== 0xff || bytes[1] !== 0xd8) {
    return null
  }

  let offset = 2
  while (offset < bytes.length) {
    if (bytes[offset] !== 0xff) {
      return null
    }
    while (offset < bytes.length && bytes[offset] === 0xff) {
      offset++
    }
    if (offset >= bytes.length) {
      return null
    }

    const marker = bytes[offset++]
    if (marker === 0x00 || marker === 0xd8) {
      return null
    }
    if (marker === 0x01 || (marker >= 0xd0 && marker <= 0xd7)) {
      continue
    }
    if (marker === 0xd9 || marker === 0xda) {
      return null
    }

    if (offset + 2 > bytes.length) {
      return null
    }
    const segmentLength = (bytes[offset] << 8) | bytes[offset + 1]
    if (segmentLength < 2 || offset + segmentLength > bytes.length) {
      return null
    }

    const isSof =
      (marker >= 0xc0 && marker <= 0xc3) ||
      (marker >= 0xc5 && marker <= 0xc7) ||
      (marker >= 0xc9 && marker <= 0xcb) ||
      (marker >= 0xcd && marker <= 0xcf)

    if (isSof) {
      if (segmentLength < 8) {
        return null
      }
      const height = (bytes[offset + 3] << 8) | bytes[offset + 4]
      const width = (bytes[offset + 5] << 8) | bytes[offset + 6]
      const components = bytes[offset + 7]
      if (
        !width ||
        !height ||
        width * height > MAX_ENHANCE_PIXELS ||
        components <= 0 ||
        segmentLength < 8 + components * 3
      ) {
        return null
      }
      return { mime: 'image/jpeg', width, height }
    }

    offset += segmentLength
  }

  return null
}

/**
 * Parses RIFF/WEBP VP8, VP8L, or VP8X dimensions from provider bytes.
 */
function inspectWebpHeader(
  bytes: Uint8Array,
): { mime: 'image/webp'; width: number; height: number } | null {
  if (
    bytes.length < 12 ||
    bytes[0] !== 0x52 ||
    bytes[1] !== 0x49 ||
    bytes[2] !== 0x46 ||
    bytes[3] !== 0x46 ||
    bytes[8] !== 0x57 ||
    bytes[9] !== 0x45 ||
    bytes[10] !== 0x42 ||
    bytes[11] !== 0x50
  ) {
    return null
  }
  if (bytes.length < 16) return null

  const chunk = String.fromCharCode(bytes[12], bytes[13], bytes[14], bytes[15])
  let width = 0
  let height = 0

  if (chunk === 'VP8 ') {
    if (bytes.length < 30 || bytes[23] !== 0x9d || bytes[24] !== 0x01 || bytes[25] !== 0x2a) {
      return null
    }
    width = (bytes[26] | (bytes[27] << 8)) & 0x3fff
    height = (bytes[28] | (bytes[29] << 8)) & 0x3fff
  } else if (chunk === 'VP8L') {
    if (bytes.length < 25 || bytes[20] !== 0x2f) {
      return null
    }
    const bits = bytes[21] | (bytes[22] << 8) | (bytes[23] << 16) | (bytes[24] << 24)
    width = (bits & 0x3fff) + 1
    height = ((bits >>> 14) & 0x3fff) + 1
  } else if (chunk === 'VP8X') {
    if (bytes.length < 30) {
      return null
    }
    width = (bytes[24] | (bytes[25] << 8) | (bytes[26] << 16)) + 1
    height = (bytes[27] | (bytes[28] << 8) | (bytes[29] << 16)) + 1
  } else {
    return null
  }

  if (!width || !height || width * height > MAX_ENHANCE_PIXELS) {
    return null
  }
  return { mime: 'image/webp', width, height }
}

function inspectInputRasterHeader(bytes: Uint8Array): RasterHeaderInfo | null {
  return inspectPngHeader(bytes, { rejectInterlacedPng: true }) ?? inspectJpegHeader(bytes)
}

function inspectProviderImageHeader(bytes: Uint8Array): ProviderImageHeaderInfo | null {
  return (
    inspectWebpHeader(bytes) ??
    inspectPngHeader(bytes, { rejectInterlacedPng: false }) ??
    inspectJpegHeader(bytes)
  )
}

function detectImageFormatFromBytes(bytes: Uint8Array): 'image/png' | 'image/jpeg' | null {
  if (
    bytes.length >= 33 &&
    PNG_SIGNATURE.every((signatureByte, idx) => bytes[idx] === signatureByte)
  ) {
    return 'image/png'
  }
  if (bytes.length >= 3 && bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff) {
    return 'image/jpeg'
  }
  return null
}

function decodeRasterImageBytes(
  bytes: Uint8Array,
  options: { rejectInterlacedPng?: boolean } = {},
): DecodedImage | null {
  const format = detectImageFormatFromBytes(bytes)
  if (!format) return null

  try {
    if (format === 'image/png') {
      const buf = Buffer.from(bytes)
      const width = buf.readUInt32BE(16)
      const height = buf.readUInt32BE(20)
      if (!width || !height || width * height > MAX_ENHANCE_PIXELS) {
        return null
      }
      if (options.rejectInterlacedPng && bytes[28] !== 0) {
        return null
      }
      const png = PNG.sync.read(buf)
      if (
        !png ||
        !png.width ||
        !png.height ||
        png.width * png.height > MAX_ENHANCE_PIXELS ||
        !png.data ||
        png.data.length !== png.width * png.height * 4
      ) {
        return null
      }
      return {
        width: png.width,
        height: png.height,
        data: new Uint8ClampedArray(png.data),
        mime: 'image/png',
      }
    }

    const decoded = jpeg.decode(bytes, {
      useTArray: true,
      maxResolutionInMP: 25,
      maxMemoryUsageInMB: 128,
    })
    if (
      !decoded ||
      !decoded.width ||
      !decoded.height ||
      decoded.width * decoded.height > MAX_ENHANCE_PIXELS ||
      !decoded.data ||
      decoded.data.length !== decoded.width * decoded.height * 4
    ) {
      return null
    }
    return {
      width: decoded.width,
      height: decoded.height,
      data: new Uint8ClampedArray(decoded.data),
      mime: 'image/jpeg',
    }
  } catch {
    return null
  }
}

type ValidatedEnhancePhotoInput = {
  rawBase64: string
  inputMime: 'image/png' | 'image/jpeg'
  dewrinkle: boolean
  backgroundHex: '#FFFFFF'
  outputFormat: 'jpeg' | 'png'
}

function validateEnhancePhotoRequest(
  body: any,
  image: string,
): { ok: true; value: ValidatedEnhancePhotoInput } | { ok: false; error: string } {
  if (body?.dewrinkle !== undefined && typeof body.dewrinkle !== 'boolean') {
    return { ok: false, error: 'Invalid dewrinkle option' }
  }
  const dewrinkle = body?.dewrinkle !== false

  let backgroundHex: '#FFFFFF' = '#FFFFFF'
  if (body?.backgroundHex !== undefined) {
    if (
      typeof body.backgroundHex !== 'string' ||
      body.backgroundHex.trim().toUpperCase() !== '#FFFFFF'
    ) {
      return { ok: false, error: 'Only #FFFFFF backgroundHex is supported' }
    }
    backgroundHex = '#FFFFFF'
  }

  let outputFormat: 'jpeg' | 'png' = 'jpeg'
  if (body?.outputFormat !== undefined) {
    if (body.outputFormat !== 'jpeg' && body.outputFormat !== 'png') {
      return { ok: false, error: 'Invalid outputFormat. Use jpeg or png.' }
    }
    outputFormat = body.outputFormat
  }

  const parsed = extractBase64FromImageInput(image)
  if (!parsed) {
    return { ok: false, error: 'Invalid image encoding' }
  }

  if (estimateBase64ByteLength(parsed.rawBase64) > MAX_IMAGE_BYTES) {
    return { ok: false, error: 'Image too large. Max 10MB.' }
  }

  const bytes = Buffer.from(parsed.rawBase64, 'base64')
  if (bytes.length > MAX_IMAGE_BYTES) {
    return { ok: false, error: 'Image too large. Max 10MB.' }
  }

  const header = inspectInputRasterHeader(bytes)
  if (!header) {
    return { ok: false, error: 'Invalid or unsupported image. Provide a valid JPEG or PNG.' }
  }

  return {
    ok: true,
    value: {
      rawBase64: parsed.rawBase64,
      inputMime: header.mime,
      dewrinkle,
      backgroundHex,
      outputFormat,
    },
  }
}

async function readAppConfigValue(
  supabaseAdmin: any,
  key: string,
): Promise<{ value: string | null; hasError: boolean }> {
  try {
    const { data, error } = await supabaseAdmin
      .from('app_config')
      .select('value')
      .eq('key', key)
      .single()
    const value = typeof data?.value === 'string' && data.value.trim() ? data.value.trim() : null
    return { value, hasError: !!error }
  } catch {
    return { value: null, hasError: true }
  }
}

function createSupabaseAdminClient(): any {
  const url = Deno.env.get('SB_URL') ?? Deno.env.get('SUPABASE_URL') ?? ''
  const key = Deno.env.get('SB_SERVICE_KEY') ?? Deno.env.get('SUPABASE_SERVICE_ROLE_KEY') ?? ''
  if (!url || !key) return null
  return createClient(url, key)
}

function buildEnhanceStudioPrompt(dewrinkle: boolean): string {
  if (dewrinkle) {
    return (
      'Edit this clothing or footwear product photo into a clean e-commerce studio shot. ' +
      '1. Remove the entire original background and surrounding objects (including armchairs, furniture, chairs, beds, floors, tiles, walls, hangers, mannequins, hands, props, tags, and cast shadows) ' +
      'and place ONLY the primary garment or shoe centered on a completely flat, solid, uniform pure white #FFFFFF studio background. ' +
      '2. Smoothly steam and iron out wrinkles, folds, and fabric creases so the item appears neatly pressed and crisp. ' +
      '3. STRICT IDENTITY LOCK: Preserve 100% of the exact item silhouette, cut, proportions, collar, buttons, zippers, laces, soles, pockets, ' +
      'exact color accuracy, fabric texture and weave, stitching, patterns, prints, embroidery, brand details, and logos. ' +
      'Do not invent accessories, alter proportions, change colors, blur logos, or add text.'
    )
  }

  return (
    'Edit this clothing or footwear product photo into a clean e-commerce studio shot. ' +
    '1. Remove the entire original background and surrounding objects (including armchairs, furniture, chairs, beds, floors, tiles, walls, hangers, mannequins, hands, props, tags, and cast shadows) ' +
    'and place ONLY the primary garment or shoe centered on a completely flat, solid, uniform pure white #FFFFFF studio background. ' +
    '2. STRICT IDENTITY LOCK: Preserve 100% of the item as photographed, including exact silhouette, cut, proportions, drape, natural texture, ' +
    'buttons, zippers, laces, soles, pockets, exact color accuracy, stitching, patterns, prints, embroidery, brand details, and logos. ' +
    'Do not invent accessories, alter proportions, change colors, blur logos, or add text.'
  )
}

function getGeminiEnhanceCandidateModels(): string[] {
  const configured = (Deno.env.get('GEMINI_IMAGE_EDIT_MODEL') || '').trim()
  return Array.from(
    new Set([configured, ...GEMINI_FALLBACK_MODELS].filter((model) => model.length > 0)),
  )
}

async function callGeminiEnhance(
  geminiKey: string,
  inputMime: 'image/png' | 'image/jpeg',
  rawBase64: string,
  dewrinkle: boolean,
  timeoutMs = ENHANCE_GEMINI_TIMEOUT_MS,
): Promise<Uint8Array | null> {
  if (timeoutMs <= 0) return null
  const models = getGeminiEnhanceCandidateModels()
  const prompt = buildEnhanceStudioPrompt(dewrinkle)
  const deadlineAt = Date.now() + timeoutMs

  for (const model of models) {
    const remainingMs = deadlineAt - Date.now()
    if (remainingMs <= 0) break

    const url = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(model)}:generateContent`
    const controller = new AbortController()
    const timer = setTimeout(() => controller.abort(), remainingMs)

    try {
      const response = await fetch(url, {
        method: 'POST',
        signal: controller.signal,
        headers: {
          'Content-Type': 'application/json',
          'x-goog-api-key': geminiKey,
        },
        body: JSON.stringify({
          contents: [
            {
              role: 'user',
              parts: [
                {
                  inlineData: {
                    mimeType: inputMime,
                    data: rawBase64,
                  },
                },
                {
                  text: prompt,
                },
              ],
            },
          ],
          generationConfig: {
            responseModalities: ['IMAGE'],
            temperature: 0.2,
          },
        }),
      })

      if (!response.ok) {
        console.warn('Gemini enhance failed:', { model, status: response.status })
        continue
      }

      const payload = await response.json()
      const candidates = Array.isArray(payload?.candidates) ? payload.candidates : []
      let foundImage: Uint8Array | null = null
      for (const candidate of candidates) {
        const parts = Array.isArray(candidate?.content?.parts) ? candidate.content.parts : []
        for (const part of parts) {
          const inline = part?.inlineData ?? part?.inline_data
          const dataStr = typeof inline?.data === 'string' ? inline.data.trim() : ''
          if (dataStr) {
            const clean = dataStr.replace(/\s+/g, '')
            if (estimateBase64ByteLength(clean) <= MAX_PROVIDER_OUTPUT_BYTES) {
              const decodedBytes = Buffer.from(clean, 'base64')
              if (decodedBytes.length > 0 && decodedBytes.length <= MAX_PROVIDER_OUTPUT_BYTES) {
                foundImage = decodedBytes
                break
              }
            }
          }
        }
        if (foundImage) break
      }

      if (foundImage) {
        return foundImage
      }

      console.warn('Gemini enhance failed:', { model, status: 'no_image' })
    } catch {
      console.warn('Gemini enhance failed:', {
        model,
        status: controller.signal.aborted ? 'timeout' : 'error',
      })
    } finally {
      clearTimeout(timer)
    }
  }

  return null
}

function resolveReplicatePredictTarget(
  modelSpec: string,
): { url: string; version?: string } | null {
  const trimmed = modelSpec.trim()
  if (!trimmed) return null

  const colonIdx = trimmed.indexOf(':')
  if (colonIdx !== -1) {
    const version = trimmed.slice(colonIdx + 1).trim()
    return version ? { url: 'https://api.replicate.com/v1/predictions', version } : null
  }

  if (/^[0-9a-f]{64}$/i.test(trimmed)) {
    return { url: 'https://api.replicate.com/v1/predictions', version: trimmed }
  }

  const parts = trimmed.split('/').filter(Boolean)
  if (parts.length === 2) {
    return {
      url: `https://api.replicate.com/v1/models/${encodeURIComponent(parts[0])}/${encodeURIComponent(parts[1])}/predictions`,
    }
  }

  return null
}

function extractReplicateOutputUrl(output: unknown): string | null {
  if (typeof output === 'string' && output.trim()) return output.trim()
  if (Array.isArray(output)) {
    for (const entry of output) {
      if (typeof entry === 'string' && entry.trim()) return entry.trim()
    }
  }
  if (output && typeof output === 'object') {
    const imageVal = (output as { image?: unknown }).image
    if (typeof imageVal === 'string' && imageVal.trim()) return imageVal.trim()
  }
  return null
}

async function fetchReplicateImageBytes(
  outputUrl: string,
  timeoutMs = REPLICATE_DOWNLOAD_TIMEOUT_MS,
): Promise<Uint8Array | null> {
  if (outputUrl.startsWith('data:')) {
    const parsed = extractBase64FromImageInput(outputUrl)
    if (!parsed) return null
    const bytes = Buffer.from(parsed.rawBase64, 'base64')
    return bytes.length <= MAX_PROVIDER_OUTPUT_BYTES ? bytes : null
  }

  if (!outputUrl.startsWith('https://')) {
    return null
  }

  if (timeoutMs <= 0) return null
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), timeoutMs)
  try {
    const response = await fetch(outputUrl, { signal: controller.signal, redirect: 'follow' })
    const finalUrl = response.url ? response.url : outputUrl
    if (!finalUrl.startsWith('https://')) {
      console.warn('Replicate output download rejected non-HTTPS redirect')
      return null
    }
    if (!response.ok) {
      console.warn('Replicate output download failed:', response.status)
      return null
    }
    const buf = new Uint8Array(await response.arrayBuffer())
    if (buf.length === 0 || buf.length > MAX_PROVIDER_OUTPUT_BYTES) return null
    return buf
  } catch {
    console.warn('Replicate output download errored')
    return null
  } finally {
    clearTimeout(timer)
  }
}

async function callReplicateEnhance(
  replicateToken: string,
  inputDataUrl: string,
  timeoutMs = ENHANCE_REPLICATE_TIMEOUT_MS,
): Promise<Uint8Array | null> {
  if (timeoutMs <= 0) return null
  const modelSpec =
    (Deno.env.get('REPLICATE_BG_REMOVAL_MODEL') || '').trim() || 'bria/remove-background'
  const target = resolveReplicatePredictTarget(modelSpec)
  if (!target) return null

  const deadlineAt = Date.now() + timeoutMs
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), timeoutMs)

  try {
    const body = target.version
      ? { version: target.version, input: { image: inputDataUrl } }
      : { input: { image: inputDataUrl } }

    const response = await fetch(target.url, {
      method: 'POST',
      signal: controller.signal,
      headers: {
        Authorization: `Token ${replicateToken}`,
        'Content-Type': 'application/json',
        Prefer: 'wait=55',
      },
      body: JSON.stringify(body),
    })

    if (!response.ok) {
      console.warn('Replicate enhance failed:', response.status)
      return null
    }

    let prediction = await response.json()
    if (!prediction || typeof prediction !== 'object') return null

    if (prediction.status === 'starting' || prediction.status === 'processing') {
      if (typeof prediction.id !== 'string' || !prediction.id.trim()) {
        return null
      }

      for (let poll = 0; poll < ENHANCE_REPLICATE_MAX_POLLS; poll++) {
        if (prediction.status !== 'starting' && prediction.status !== 'processing') break
        await sleep(ENHANCE_REPLICATE_POLL_DELAY_MS)
        const pollResponse = await fetch(
          `https://api.replicate.com/v1/predictions/${encodeURIComponent(prediction.id.trim())}`,
          {
            signal: controller.signal,
            headers: {
              Authorization: `Token ${replicateToken}`,
              Accept: 'application/json',
            },
          },
        )
        if (!pollResponse.ok) {
          console.warn('Replicate enhance poll failed:', pollResponse.status)
          return null
        }
        prediction = await pollResponse.json()
        if (!prediction || typeof prediction !== 'object') return null
      }
    }

    if (prediction.status !== 'succeeded') {
      return null
    }

    const outputUrl = extractReplicateOutputUrl(prediction.output)
    if (!outputUrl) return null

    const downloadBudgetMs = Math.min(REPLICATE_DOWNLOAD_TIMEOUT_MS, deadlineAt - Date.now())
    if (downloadBudgetMs <= 0) return null
    return await fetchReplicateImageBytes(outputUrl, downloadBudgetMs)
  } catch {
    console.warn('Replicate enhance request errored')
    return null
  } finally {
    clearTimeout(timer)
  }
}

function compositeAlphaOntoWhite(data: Uint8ClampedArray): Uint8ClampedArray {
  const out = new Uint8ClampedArray(data.length)
  for (let idx = 0; idx < data.length; idx += 4) {
    const a = data[idx + 3]
    if (a === 255) {
      out[idx] = data[idx]
      out[idx + 1] = data[idx + 1]
      out[idx + 2] = data[idx + 2]
      out[idx + 3] = 255
    } else if (a === 0) {
      out[idx] = 255
      out[idx + 1] = 255
      out[idx + 2] = 255
      out[idx + 3] = 255
    } else {
      const alpha = a / 255
      const inv = 1 - alpha
      out[idx] = Math.round(data[idx] * alpha + 255 * inv)
      out[idx + 1] = Math.round(data[idx + 1] * alpha + 255 * inv)
      out[idx + 2] = Math.round(data[idx + 2] * alpha + 255 * inv)
      out[idx + 3] = 255
    }
  }
  return out
}

function isNearWhiteBackgroundRgb(
  data: Uint8ClampedArray,
  pixelIndex: number,
): boolean {
  const idx = pixelIndex * 4
  const r = data[idx]
  const g = data[idx + 1]
  const b = data[idx + 2]
  if (r < 238 || g < 238 || b < 238) return false
  const max = r > g ? (r > b ? r : b) : (g > b ? g : b)
  const min = r < g ? (r < b ? r : b) : (g < b ? g : b)
  return max - min <= 18
}

function snapBorderWhiteAndFeatherEdges(
  data: Uint8ClampedArray,
  width: number,
  height: number,
): Uint8ClampedArray {
  const total = width * height
  const visited = new Uint8Array(total)
  const bgMask = new Uint8Array(total)
  const queue = new Uint32Array(total)
  let head = 0
  let tail = 0

  const tryVisit = (index: number) => {
    if (visited[index]) return
    visited[index] = 1
    if (!isNearWhiteBackgroundRgb(data, index)) return
    bgMask[index] = 1
    queue[tail++] = index
  }

  for (let x = 0; x < width; x++) {
    tryVisit(x)
    if (height > 1) tryVisit((height - 1) * width + x)
  }
  for (let y = 1; y < height - 1; y++) {
    tryVisit(y * width)
    if (width > 1) tryVisit(y * width + (width - 1))
  }

  while (head < tail) {
    const current = queue[head++]
    const x = current % width
    const y = (current - x) / width
    if (x > 0) tryVisit(current - 1)
    if (x + 1 < width) tryVisit(current + 1)
    if (y > 0) tryVisit(current - width)
    if (y + 1 < height) tryVisit(current + width)
  }

  const out = new Uint8ClampedArray(data)

  for (let p = 0; p < total; p++) {
    const idx = p * 4
    if (bgMask[p]) {
      out[idx] = 255
      out[idx + 1] = 255
      out[idx + 2] = 255
      out[idx + 3] = 255
      continue
    }

    const x = p % width
    const y = (p - x) / width
    const touchesBackground =
      (x > 0 && bgMask[p - 1] === 1) ||
      (x + 1 < width && bgMask[p + 1] === 1) ||
      (y > 0 && bgMask[p - width] === 1) ||
      (y + 1 < height && bgMask[p + width] === 1)

    if (touchesBackground) {
      const r = out[idx]
      const g = out[idx + 1]
      const b = out[idx + 2]
      const min = r < g ? (r < b ? r : b) : (g < b ? g : b)
      const max = r > g ? (r > b ? r : b) : (g > b ? g : b)
      if (min >= 216 && max - min <= 22) {
        const blend = clamp(((min - 216) / 22) * 0.55, 0, 0.55)
        out[idx] = Math.round(r + (255 - r) * blend)
        out[idx + 1] = Math.round(g + (255 - g) * blend)
        out[idx + 2] = Math.round(b + (255 - b) * blend)
      }
    }
    out[idx + 3] = 255
  }

  return out
}

function postProcessStudioWhite(
  providerBytes: Uint8Array,
  outputFormat: 'jpeg' | 'png',
): {
  dataUrl: string
  mimeType: 'image/jpeg' | 'image/png' | 'image/webp'
  width: number
  height: number
} | null {
  const header = inspectProviderImageHeader(providerBytes)
  if (!header) return null

  if (header.mime === 'image/webp') {
    if (providerBytes.length > MAX_IMAGE_BYTES) return null
    return {
      dataUrl: `data:image/webp;base64,${Buffer.from(providerBytes).toString('base64')}`,
      mimeType: 'image/webp',
      width: header.width,
      height: header.height,
    }
  }

  if (header.width * header.height > MAX_POSTPROCESS_PIXELS) {
    if (providerBytes.length > MAX_IMAGE_BYTES) return null
    return {
      dataUrl: `data:${header.mime};base64,${Buffer.from(providerBytes).toString('base64')}`,
      mimeType: header.mime,
      width: header.width,
      height: header.height,
    }
  }

  const decoded = decodeRasterImageBytes(providerBytes, { rejectInterlacedPng: false })
  if (!decoded) return null

  let hasTransparency = false
  for (let i = 3; i < decoded.data.length; i += 4) {
    if (decoded.data[i] < 255) {
      hasTransparency = true
      break
    }
  }

  const processed = hasTransparency
    ? compositeAlphaOntoWhite(decoded.data)
    : snapBorderWhiteAndFeatherEdges(decoded.data, decoded.width, decoded.height)

  if (outputFormat === 'png') {
    const png = new PNG({ width: decoded.width, height: decoded.height })
    png.data = Buffer.from(processed)
    const pngBuffer = PNG.sync.write(png)
    if (pngBuffer.length <= MAX_IMAGE_BYTES) {
      return {
        dataUrl: `data:image/png;base64,${Buffer.from(pngBuffer).toString('base64')}`,
        mimeType: 'image/png',
        width: decoded.width,
        height: decoded.height,
      }
    }
  }

  const jpegEncoded = jpeg.encode(
    {
      width: decoded.width,
      height: decoded.height,
      data: Buffer.from(processed),
    },
    95,
  )
  if (!jpegEncoded?.data || jpegEncoded.data.length > MAX_IMAGE_BYTES) {
    return null
  }

  return {
    dataUrl: `data:image/jpeg;base64,${Buffer.from(jpegEncoded.data).toString('base64')}`,
    mimeType: 'image/jpeg',
    width: decoded.width,
    height: decoded.height,
  }
}

async function signVercelEnhanceTransport(
  secret: string,
  bodyBytes: Uint8Array,
): Promise<{
  'x-enhance-timestamp': string
  'x-enhance-nonce': string
  'x-enhance-signature': string
}> {
  const timestamp = String(Date.now())
  const nonce = crypto.randomUUID()
  const digestBuf = await crypto.subtle.digest('SHA-256', new Uint8Array(bodyBytes))
  const bodyHash = Array.from(new Uint8Array(digestBuf), (b) =>
    b.toString(16).padStart(2, '0'),
  ).join('')
  const encoder = new TextEncoder()
  const key = await crypto.subtle.importKey(
    'raw',
    encoder.encode(secret),
    { name: 'HMAC', hash: 'SHA-256' },
    false,
    ['sign'],
  )
  const sigBuf = await crypto.subtle.sign(
    'HMAC',
    key,
    encoder.encode(`${timestamp}\n${nonce}\n${bodyHash}`),
  )
  const signature = Array.from(new Uint8Array(sigBuf), (b) =>
    b.toString(16).padStart(2, '0'),
  ).join('')
  return {
    'x-enhance-timestamp': timestamp,
    'x-enhance-nonce': nonce,
    'x-enhance-signature': signature,
  }
}

async function callVercelStudioEnhance(
  vercelUrl: string,
  vercelSecret: string,
  inputMime: 'image/png' | 'image/jpeg',
  inputBytes: Uint8Array,
  dewrinkle: boolean,
  outputFormat: 'jpeg' | 'png',
  timeoutMs = ENHANCE_VERCEL_TIMEOUT_MS,
): Promise<{ bytes: Uint8Array; pureWhite: boolean } | null> {
  if (timeoutMs <= 0) return null
  if (!vercelUrl.startsWith('https://') || vercelSecret.length < 32) {
    return null
  }
  if (inputBytes.length === 0 || inputBytes.length > MAX_VERCEL_BODY_BYTES) {
    return null
  }

  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), timeoutMs)

  try {
    const transportHeaders = await signVercelEnhanceTransport(vercelSecret, inputBytes)
    const response = await fetch(vercelUrl, {
      method: 'POST',
      signal: controller.signal,
      headers: {
        'Content-Type': inputMime,
        'x-enhance-dewrinkle': dewrinkle ? 'true' : 'false',
        'x-enhance-format': outputFormat,
        ...transportHeaders,
      },
      body: new Uint8Array(inputBytes),
    })

    if (!response.ok) {
      console.warn('Vercel studio enhance failed:', { status: response.status })
      return null
    }

    const bytes = new Uint8Array(await response.arrayBuffer())
    if (bytes.length === 0 || bytes.length > MAX_PROVIDER_OUTPUT_BYTES) {
      return null
    }
    const pureWhite = response.headers.get('x-enhance-pure-white') === '1'
    return { bytes, pureWhite }
  } catch {
    console.warn('Vercel studio enhance request errored')
    return null
  } finally {
    clearTimeout(timer)
  }
}

async function handleEnhancePhoto(input: ValidatedEnhancePhotoInput): Promise<Response> {
  const startedAt = Date.now()
  let geminiKey = (Deno.env.get('GEMINI_API_KEY') || '').trim()
  let vercelUrl = (Deno.env.get('VERCEL_ENHANCE_URL') || '').trim()
  let vercelSecret = (Deno.env.get('VERCEL_ENHANCE_SECRET') || '').trim()
  let replicateToken = (Deno.env.get('REPLICATE_API_TOKEN') || '').trim()

  if (!geminiKey || !vercelUrl || !vercelSecret || !replicateToken) {
    const supabaseAdmin = createSupabaseAdminClient()
    if (supabaseAdmin) {
      const queries: Array<Promise<{ key: string; value: string | null }>> = []
      if (!geminiKey) {
        queries.push(
          readAppConfigValue(supabaseAdmin, 'gemini_api_key').then((res) => ({
            key: 'gemini_api_key',
            value: res.value,
          })),
          readAppConfigValue(supabaseAdmin, 'gemini_token').then((res) => ({
            key: 'gemini_token',
            value: res.value,
          })),
        )
      }
      if (!vercelUrl) {
        queries.push(
          readAppConfigValue(supabaseAdmin, 'vercel_enhance_url').then((res) => ({
            key: 'vercel_enhance_url',
            value: res.value,
          })),
        )
      }
      if (!vercelSecret) {
        queries.push(
          readAppConfigValue(supabaseAdmin, 'vercel_enhance_secret').then((res) => ({
            key: 'vercel_enhance_secret',
            value: res.value,
          })),
        )
      }
      if (!replicateToken) {
        queries.push(
          readAppConfigValue(supabaseAdmin, 'replicate_token').then((res) => ({
            key: 'replicate_token',
            value: res.value,
          })),
        )
      }

      const results = await Promise.all(queries)
      const byKey = new Map(results.map((r) => [r.key, r.value]))
      if (!geminiKey) {
        geminiKey = byKey.get('gemini_api_key') || byKey.get('gemini_token') || ''
      }
      if (!vercelUrl) {
        vercelUrl = byKey.get('vercel_enhance_url') || ''
      }
      if (!vercelSecret) {
        vercelSecret = byKey.get('vercel_enhance_secret') || ''
      }
      if (!replicateToken) {
        replicateToken = byKey.get('replicate_token') || ''
      }
    }
  }

  const hasVercelCompute = vercelUrl.startsWith('https://') && vercelSecret.length >= 32
  if (!geminiKey && !hasVercelCompute && !replicateToken) {
    return jsonResponse({ success: false, error: 'enhance_unavailable' }, 503)
  }

  let output: {
    dataUrl: string
    mimeType: 'image/jpeg' | 'image/png' | 'image/webp'
    width: number
    height: number
  } | null = null
  let provider: 'gemini' | 'vercel_studio' | 'replicate' | null = null

  const enhanceDeadlineAt = startedAt + ENHANCE_TOTAL_BUDGET_MS

  if (geminiKey) {
    const geminiTimeoutMs = Math.min(ENHANCE_GEMINI_TIMEOUT_MS, enhanceDeadlineAt - Date.now())
    if (geminiTimeoutMs > 0) {
      const geminiBytes = await callGeminiEnhance(
        geminiKey,
        input.inputMime,
        input.rawBase64,
        input.dewrinkle,
        geminiTimeoutMs,
      )
      if (geminiBytes) {
        output = postProcessStudioWhite(geminiBytes, input.outputFormat)
        if (output) provider = 'gemini'
      }
    }
  }

  if (!output && hasVercelCompute) {
    const vercelTimeoutMs = Math.min(ENHANCE_VERCEL_TIMEOUT_MS, enhanceDeadlineAt - Date.now())
    if (vercelTimeoutMs > 0) {
      const inputBytes = Buffer.from(input.rawBase64, 'base64')
      const vercelRes = await callVercelStudioEnhance(
        vercelUrl,
        vercelSecret,
        input.inputMime,
        inputBytes,
        input.dewrinkle,
        input.outputFormat,
        vercelTimeoutMs,
      )
      if (vercelRes) {
        const header = inspectProviderImageHeader(vercelRes.bytes)
        if (header && vercelRes.bytes.length <= MAX_IMAGE_BYTES) {
          if (
            vercelRes.pureWhite &&
            (header.mime === 'image/jpeg' || header.mime === 'image/png')
          ) {
            output = {
              dataUrl: `data:${header.mime};base64,${Buffer.from(vercelRes.bytes).toString('base64')}`,
              mimeType: header.mime,
              width: header.width,
              height: header.height,
            }
          } else {
            output = postProcessStudioWhite(vercelRes.bytes, input.outputFormat)
          }
          if (output) provider = 'vercel_studio'
        }
      }
    }
  }

  if (!output && replicateToken) {
    const replicateTimeoutMs = Math.min(ENHANCE_REPLICATE_TIMEOUT_MS, enhanceDeadlineAt - Date.now())
    if (replicateTimeoutMs > 0) {
      const inputDataUrl = `data:${input.inputMime};base64,${input.rawBase64}`
      const replicateBytes = await callReplicateEnhance(
        replicateToken,
        inputDataUrl,
        replicateTimeoutMs,
      )
      if (replicateBytes) {
        output = postProcessStudioWhite(replicateBytes, input.outputFormat)
        if (output) provider = 'replicate'
      }
    }
  }

  if (!output || !provider) {
    return jsonResponse({ success: false, error: 'enhance_unavailable' }, 503)
  }

  return jsonResponse(
    {
      success: true,
      enhancedImageDataUrl: output.dataUrl,
      enhancedUrl: output.dataUrl,
      cutoutUrl: output.dataUrl,
      mimeType: output.mimeType,
      width: output.width,
      height: output.height,
      provider,
      dewrinkled: input.dewrinkle,
      backgroundHex: input.backgroundHex,
      latencyMs: Date.now() - startedAt,
    },
    200,
  )
}

function buildClothingClassificationPrompt(): string {
  return `Analyze only the primary clothing item in this image.
Ignore price tags, sale badges, screenshot UI, text overlays, icons, mannequins, hangers, hands, and background props.
If multiple objects are visible, select ONE garment and keep ALL attributes tied to that same garment.
For a person wearing layers, select the garment actually worn over the torso and arms. Ignore a separate knit garment or scarf merely draped over the shoulders.
Never combine the color of a draped garment with the pockets, lining, shape, or category of the torso garment.
Report material as null when fabric cannot be identified from the image; do not invent a fabric name.
Return ONLY a valid JSON object with these exact fields:
{"category":"t-shirt|shirt|blouse|sweater|hoodie|jacket|coat|cardigan|dress|skirt|pants|jeans|shorts|shoes|sneakers|boots|sandals|bag|hat|scarf|belt|clothing","section":"tops|bottoms|dresses|outerwear|shoes|accessories|other","style":"casual|formal|sport|semi_classic|elegant|minimalist|other","color":"MUST be exactly one of: black|white|grey|beige|cream|brown|red|pink|orange|yellow|green|teal|blue|navy|purple|multicolor","material":"fabric or null","description":"1-2 sentence description of the garment only","shoeType":"ONLY for shoes, else null: penny_loafer|bit_loafer|tassel_loafer|driving_moccasin|boat_shoe|oxford|derby|sneaker|sandal|boot|other"}
Use category shoes for loafers, boat shoes, drivers, oxfords, derbies, heels or flats; never label these sneakers. Use shoeType only for footwear, otherwise null. Do not claim an unseen sole construction.
Footwear rule: a soft unstructured slip-on with tie laces and a pebbled sole is a driving_moccasin, NOT a loafer. Structured slip-ons with a saddle/strap (penny), metal bit, or tassels are loafers — name the subtype. Drivers sit a full formality tier below loafers and never pair with tailoring.
For the color field: choose the single best match from the allowed list. Use 'navy' for dark blue, 'teal' for blue-green, 'pink' for light red/coral/rose, 'multicolor' for patterns/prints.
Return valid JSON only.`
}

function buildMultiGarmentDetectionPrompt(): string {
  return `Detect ALL distinct clearly visible clothing items, footwear, and fashion accessories in this closet or wardrobe frame (up to 8 items per frame).
Ignore hangers, closet rods, shelves, doors, walls, floor, skin/mannequins, UI badges, price tags, and edge slivers that are less than 25% visible.
Do not merge separate side-by-side hanging garments into one bounding box; emit one item object per distinct visible garment with a tight bounding box "bbox_xyxy": [x1, y1, x2, y2] (left, top, right, bottom) in 0..1000 integer coordinates (or 0.0..1.0 normalized).
If the frame shows only an empty closet, wall, door, rod, or bare hangers with no clearly visible garments, return {"items":[]}.
Report material as null when fabric cannot be identified from the image; do not invent a fabric name.
Return ONLY valid JSON matching this exact schema:
{"items":[{"category":"t-shirt|shirt|blouse|sweater|hoodie|jacket|coat|cardigan|blazer|vest|dress|skirt|pants|trousers|jeans|shorts|shoes|sneakers|boots|sandals|bag|hat|scarf|belt|clothing","section":"tops|bottoms|dresses|outerwear|shoes|accessories","specificType":"concise specific item name","style":"casual|formal|sport|semi_classic|elegant|minimalist|other","color":"black|white|grey|beige|cream|brown|red|pink|orange|yellow|green|teal|blue|navy|purple|multicolor","colorHex":"#RRGGBB","pattern":"solid|striped|checkered|plaid|printed|textured","material":"fabric or null","description":"1-2 sentence description of this item only","confidence":0.0,"bbox_xyxy":[100,120,350,650]}]}
Return valid JSON only.`
}

function parseNvidiaResponseText(responseText: string): any {
  try {
    return JSON.parse(responseText)
  } catch {
    const sseMatch = responseText.match(/data:\s*(\{[\s\S]*\})/)
    if (sseMatch) {
      try {
        return JSON.parse(sseMatch[1])
      } catch {
        // fall through to broad JSON extraction
      }
    }

    const jsonMatch = responseText.match(/\{[\s\S]*\}/)
    if (jsonMatch) {
      try {
        return JSON.parse(jsonMatch[0])
      } catch {
        return {}
      }
    }
  }

  return {}
}

function extractAssistantContentText(envelope: any): string | null {
  const content = envelope?.choices?.[0]?.message?.content
  if (typeof content === 'string') return content
  if (Array.isArray(content)) {
    const joined = content
      .map((part: any) => (typeof part === 'string' ? part : typeof part?.text === 'string' ? part.text : ''))
      .join('\n')
      .trim()
    return joined || null
  }
  return null
}

function stripTrailingJsonCommas(text: string): string {
  return text.replace(/,\s*([}\]])/g, '$1')
}

function tryParseJsonCandidate(raw: string): unknown | null {
  const trimmed = raw.trim()
  if (!trimmed) return null
  try {
    return JSON.parse(trimmed)
  } catch {
    try {
      return JSON.parse(stripTrailingJsonCommas(trimmed))
    } catch {
      return null
    }
  }
}

function extractBalancedJsonSlices(text: string): string[] {
  const slices: string[] = []
  let i = 0
  while (i < text.length) {
    const ch = text[i]
    if (ch !== '{' && ch !== '[') {
      i++
      continue
    }
    const open = ch
    const close = ch === '{' ? '}' : ']'
    let depth = 0
    let inString = false
    let escaped = false
    let end = -1
    for (let j = i; j < text.length; j++) {
      const c = text[j]
      if (inString) {
        if (escaped) {
          escaped = false
        } else if (c === '\\') {
          escaped = true
        } else if (c === '"') {
          inString = false
        }
        continue
      }
      if (c === '"') {
        inString = true
      } else if (c === open) {
        depth++
      } else if (c === close) {
        depth--
        if (depth === 0) {
          end = j
          break
        }
      }
    }
    if (end !== -1) {
      slices.push(text.slice(i, end + 1))
      i = end + 1
    } else {
      i++
    }
  }
  return slices
}

function recoverTruncatedItemsArray(text: string): Record<string, unknown>[] | null {
  const itemsMatch = /"items"\s*:\s*\[/i.exec(text)
  if (!itemsMatch) return null
  const startIdx = itemsMatch.index + itemsMatch[0].length
  const recovered: Record<string, unknown>[] = []
  let i = startIdx
  while (i < text.length) {
    while (i < text.length && /[\s,]/.test(text[i])) i++
    if (i >= text.length || text[i] === ']') break
    if (text[i] !== '{') break
    let depth = 0
    let inString = false
    let escaped = false
    let end = -1
    for (let j = i; j < text.length; j++) {
      const c = text[j]
      if (inString) {
        if (escaped) {
          escaped = false
        } else if (c === '\\') {
          escaped = true
        } else if (c === '"') {
          inString = false
        }
        continue
      }
      if (c === '"') {
        inString = true
      } else if (c === '{') {
        depth++
      } else if (c === '}') {
        depth--
        if (depth === 0) {
          end = j
          break
        }
      }
    }
    if (end === -1) break
    const parsed = tryParseJsonCandidate(text.slice(i, end + 1))
    if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
      recovered.push(parsed as Record<string, unknown>)
    }
    i = end + 1
  }
  return recovered.length > 0 ? recovered : null
}

function coerceMultiGarmentPayload(
  parsed: unknown,
  allowSingleObject = true,
): Record<string, unknown> | null {
  if (Array.isArray(parsed)) {
    if (parsed.every((entry) => entry && typeof entry === 'object' && !Array.isArray(entry))) {
      return { items: parsed }
    }
    return null
  }
  if (!parsed || typeof parsed !== 'object') return null
  const obj = parsed as Record<string, unknown>
  if (Array.isArray(obj.items)) {
    return obj
  }
  if (
    allowSingleObject &&
    obj.items === undefined &&
    typeof obj.category === 'string' &&
    obj.category.trim().length > 0 &&
    (Array.isArray(obj.bbox) || Array.isArray(obj.bbox_xyxy) || Array.isArray(obj.box_2d))
  ) {
    return { items: [obj] }
  }
  return null
}

function parseMultiGarmentContent(content: string): Record<string, unknown> | null {
  let cleaned = content.replace(/<think>[\s\S]*?<\/think>/gi, '').trim()
  if (!cleaned) return null
  if (/<think>/i.test(cleaned)) {
    const withoutOpenThink = cleaned.replace(/^[\s\S]*?<think>/i, '')
    const firstJsonIdx = withoutOpenThink.search(/[\[{]/)
    if (firstJsonIdx >= 0) {
      cleaned = withoutOpenThink.slice(firstJsonIdx).trim()
    }
  }

  const fenceRegex = /```(?:json)?\s*([\s\S]*?)```/gi
  let fenceMatch: RegExpExecArray | null
  while ((fenceMatch = fenceRegex.exec(cleaned)) !== null) {
    const parsedFence = tryParseJsonCandidate(fenceMatch[1])
    const coerced = coerceMultiGarmentPayload(parsedFence, true)
    if (coerced) return coerced
  }

  const direct = coerceMultiGarmentPayload(tryParseJsonCandidate(cleaned), true)
  if (direct) return direct

  const slices = extractBalancedJsonSlices(cleaned)
  for (const slice of slices) {
    const coerced = coerceMultiGarmentPayload(tryParseJsonCandidate(slice), false)
    if (coerced) return coerced
  }

  const recovered = recoverTruncatedItemsArray(cleaned)
  if (recovered) {
    return { items: recovered }
  }

  for (const slice of slices) {
    const coerced = coerceMultiGarmentPayload(tryParseJsonCandidate(slice), true)
    if (coerced) return coerced
  }

  return null
}

function parseClassificationContent(content: string): any {
  try {
    const cleaned = content.replace(/<think>[\s\S]*?<\/think>/gi, '')
    const match = cleaned.match(/\{[\s\S]*\}/)
    return match ? JSON.parse(match[0]) : null
  } catch { return null }
}

function mapCategoryToSection(rawCategory: string, rawSection?: string): string {
  const normalizedSection = String(rawSection || '').toLowerCase().trim()
  if (['tops', 'bottoms', 'dresses', 'outerwear', 'shoes', 'accessories', 'other'].includes(normalizedSection)) {
    return normalizedSection
  }

  const labelToSection: Record<string, string> = {
    't-shirt': 'tops',
    shirt: 'tops',
    blouse: 'tops',
    sweater: 'tops',
    hoodie: 'tops',
    cardigan: 'tops',
    top: 'tops',
    jacket: 'outerwear',
    coat: 'outerwear',
    blazer: 'outerwear',
    vest: 'outerwear',
    dress: 'dresses',
    skirt: 'bottoms',
    pants: 'bottoms',
    trousers: 'bottoms',
    jeans: 'bottoms',
    shorts: 'bottoms',
    shoes: 'shoes',
    sneakers: 'shoes',
    boots: 'shoes',
    sandals: 'shoes',
    bag: 'accessories',
    hat: 'accessories',
    scarf: 'accessories',
    belt: 'accessories',
    accessories: 'accessories',
  }

  return labelToSection[String(rawCategory || '').toLowerCase()] || 'other'
}

function normalizeMultiGarmentCategory(rawCategory: string, rawSpecificType: string): string {
  const candidates = [rawCategory, rawSpecificType.toLowerCase()].filter(Boolean)
  for (const candidate of candidates) {
    if ((CANONICAL_CATEGORIES as readonly string[]).includes(candidate) && candidate !== 'clothing') {
      return candidate
    }
    if (MULTI_GARMENT_CATEGORY_ALIASES[candidate]) {
      return MULTI_GARMENT_CATEGORY_ALIASES[candidate]
    }
  }

  const combined = `${rawCategory} ${rawSpecificType}`.toLowerCase()
  if (/\bblazer\b|\bsuit jacket\b|\bsport coat\b/.test(combined)) return 'blazer'
  if (/\bcardigan\b/.test(combined)) return 'cardigan'
  if (/\bjacket\b|\bbomber\b|\bwindbreaker\b|\bovershirt\b/.test(combined)) return 'jacket'
  if (/\bcoat\b|\bparka\b|\btrench\b|\bovercoat\b/.test(combined)) return 'coat'
  if (/\bvest\b|\bgilet\b/.test(combined)) return 'vest'
  if (/\bhoodie\b|\bsweatshirt\b/.test(combined)) return 'hoodie'
  if (/\bsweater\b|\bpullover\b|\bknit\b|\bturtleneck\b|\bjumper\b/.test(combined)) return 'sweater'
  if (/\bt-shirt\b|\btshirt\b|\btee\b/.test(combined)) return 't-shirt'
  if (/\bblouse\b/.test(combined)) return 'blouse'
  if (/\bshirt\b|\bpolo\b|\boxford\b/.test(combined)) return 'shirt'
  if (/\bdress\b|\bgown\b|\bjumpsuit\b|\bromper\b/.test(combined)) return 'dress'
  if (/\bskirt\b/.test(combined)) return 'skirt'
  if (/\bjeans\b|\bdenim\b/.test(combined)) return 'jeans'
  if (/\bshorts\b/.test(combined)) return 'shorts'
  if (/\btrousers\b/.test(combined)) return 'trousers'
  if (/\bpants\b|\bchinos\b|\bslacks\b/.test(combined)) return 'pants'
  if (/\bsneakers\b|\btrainers\b/.test(combined)) return 'sneakers'
  if (/\bboots\b/.test(combined)) return 'boots'
  if (/\bsandals\b/.test(combined)) return 'sandals'
  if (/\bshoes\b|\bloafer\b|\boxford\b|\bderby\b|\bheel\b|\bflat\b|\bmoccasin\b/.test(combined)) return 'shoes'
  if (/\bbag\b|\btote\b|\bpurse\b|\bbackpack\b/.test(combined)) return 'bag'
  if (/\bhat\b|\bcap\b|\bbeanie\b/.test(combined)) return 'hat'
  if (/\bscarf\b/.test(combined)) return 'scarf'
  if (/\bbelt\b/.test(combined)) return 'belt'
  if (/\btop\b/.test(combined)) return 'top'

  return 'clothing'
}

function resolveMultiGarmentSection(
  category: string,
  rawSection: unknown,
  specificType: string,
  description: string,
): string {
  const fromCategory = mapCategoryToSection(category)
  if ((CANONICAL_SECTIONS as readonly string[]).includes(fromCategory)) {
    return fromCategory
  }

  const sectionText = typeof rawSection === 'string' ? rawSection.trim().toLowerCase() : ''
  const sectionAliases: Record<string, string> = {
    top: 'tops',
    tops: 'tops',
    bottom: 'bottoms',
    bottoms: 'bottoms',
    dress: 'dresses',
    dresses: 'dresses',
    outerwear: 'outerwear',
    shoe: 'shoes',
    shoes: 'shoes',
    accessory: 'accessories',
    accessories: 'accessories',
  }
  if (sectionAliases[sectionText]) {
    return sectionAliases[sectionText]
  }

  const text = `${specificType} ${description}`.toLowerCase()
  if (/\b(jacket|coat|blazer|vest|parka|trench|overcoat)\b/.test(text)) return 'outerwear'
  if (/\b(pant|trouser|jean|chino|skirt|short)\b/.test(text)) return 'bottoms'
  if (/\b(dress|gown|jumpsuit)\b/.test(text)) return 'dresses'
  if (/\b(shoe|sneaker|boot|sandal|loafer|heel)\b/.test(text)) return 'shoes'
  if (/\b(bag|hat|scarf|belt|watch|sunglass)\b/.test(text)) return 'accessories'
  return 'tops'
}

function normalizeCanonicalColor(rawColor: unknown): string {
  const text = typeof rawColor === 'string' ? rawColor.trim().toLowerCase() : ''
  if (!text) return 'grey'
  if ((CANONICAL_COLORS as readonly string[]).includes(text)) return text
  if (/\b(black|charcoal|ebony|jet|onyx)\b/.test(text)) return 'black'
  if (/\b(white|ivory|off-white|off white|snow|chalk)\b/.test(text)) return 'white'
  if (/\b(grey|gray|silver|slate|ash|heather|stone)\b/.test(text)) return 'grey'
  if (/\b(cream|ecru|champagne|vanilla|oatmeal)\b/.test(text)) return 'cream'
  if (/\b(beige|tan|khaki|sand|camel|taupe|nude|wheat)\b/.test(text)) return 'beige'
  if (/\b(brown|chocolate|mocha|espresso|cognac|chestnut|rust|bronze|mahogany)\b/.test(text)) return 'brown'
  if (/\b(pink|coral|blush|rose|fuchsia|salmon|magenta)\b/.test(text)) return 'pink'
  if (/\b(red|burgundy|wine|maroon|crimson|scarlet|garnet|oxblood)\b/.test(text)) return 'red'
  if (/\b(orange|amber|terracotta|apricot|peach|tangerine)\b/.test(text)) return 'orange'
  if (/\b(yellow|gold|mustard|lemon|ochre)\b/.test(text)) return 'yellow'
  if (/\b(teal|turquoise|aqua|cyan|seafoam|petrol)\b/.test(text)) return 'teal'
  if (/\b(green|olive|forest|sage|mint|emerald|lime|moss|hunter)\b/.test(text)) return 'green'
  if (/\b(navy|midnight|dark blue|indigo)\b/.test(text)) return 'navy'
  if (/\b(blue|denim|cobalt|royal|sky|azure|chambray)\b/.test(text)) return 'blue'
  if (/\b(purple|violet|lavender|lilac|plum|mauve|aubergine)\b/.test(text)) return 'purple'
  if (/\b(multi|multicolor|multicolour|rainbow|floral|patterned)\b/.test(text)) return 'multicolor'
  return 'grey'
}

function normalizeColorHex(rawHex: unknown, canonicalColor: string): string {
  if (typeof rawHex === 'string') {
    const trimmed = rawHex.trim()
    if (/^#[0-9a-fA-F]{6}$/.test(trimmed)) return trimmed.toUpperCase()
    if (/^[0-9a-fA-F]{6}$/.test(trimmed)) return `#${trimmed.toUpperCase()}`
    if (/^#[0-9a-fA-F]{3}$/.test(trimmed)) {
      const [r, g, b] = trimmed.slice(1).toUpperCase().split('')
      return `#${r}${r}${g}${g}${b}${b}`
    }
  }
  return CANONICAL_COLOR_HEX[canonicalColor] ?? '#808080'
}

function normalizePattern(rawPattern: unknown): string {
  const text = typeof rawPattern === 'string' ? rawPattern.trim().toLowerCase() : ''
  if (!text) return 'solid'
  if ((CANONICAL_PATTERNS as readonly string[]).includes(text)) return text
  if (/stripe|pinstripe/.test(text)) return 'striped'
  if (/check|gingham|houndstooth/.test(text)) return 'checkered'
  if (/plaid|tartan/.test(text)) return 'plaid'
  if (/print|floral|graphic|polka|camo|pattern/.test(text)) return 'printed'
  if (/textur|ribbed|knit|cable|corduroy|boucle|tweed|waffle|quilt|herringbone/.test(text)) return 'textured'
  if (/solid|plain|none/.test(text)) return 'solid'
  return 'solid'
}

function normalizeStyle(rawStyle: unknown): string {
  const text = typeof rawStyle === 'string' ? rawStyle.trim().toLowerCase() : ''
  if ((CANONICAL_STYLES as readonly string[]).includes(text)) return text
  if (/smart|business|classic/.test(text)) return 'semi_classic'
  if (/sport|athletic|athleisure|gym/.test(text)) return 'sport'
  if (/formal|tailor|evening|black tie/.test(text)) return 'formal'
  if (/minimal/.test(text)) return 'minimalist'
  if (/elegant|chic|luxury/.test(text)) return 'elegant'
  if (/casual|everyday|street/.test(text)) return 'casual'
  return 'other'
}

function normalizeBBox(raw: unknown): MultiGarmentBBox | null {
  if (!Array.isArray(raw) || raw.length < 4) return null
  const [rx, ry, rw, rh] = raw.slice(0, 4).map(Number)
  if (![rx, ry, rw, rh].every(Number.isFinite) || rw <= 0 || rh <= 0) return null
  const x1 = clamp(rx, 0, 1)
  const y1 = clamp(ry, 0, 1)
  const x2 = clamp(rx + rw, 0, 1)
  const y2 = clamp(ry + rh, 0, 1)
  const w = Math.max(0, x2 - x1)
  const h = Math.max(0, y2 - y1)
  if (w <= 0 || h <= 0) return null
  const round4 = (n: number) => Math.round(n * 10000) / 10000
  return [round4(x1), round4(y1), round4(w), round4(h)]
}

function normalizeMaterial(raw: unknown): string | null {
  const trimmed = typeof raw === 'string' ? raw.trim() : ''
  return trimmed && !['null', 'none', 'unknown', 'unspecified', 'fabric'].includes(trimmed.toLowerCase())
    ? trimmed
    : null
}

function normalizeBBoxFromItem(item: Record<string, unknown>): MultiGarmentBBox | null {
  const round4 = (n: number) => Math.round(n * 10000) / 10000
  const xyxyRaw = item.bbox_xyxy ?? item.box_2d
  if (Array.isArray(xyxyRaw) && xyxyRaw.length >= 4) {
    let [x1, y1, x2, y2] = xyxyRaw.slice(0, 4).map(Number)
    if (![x1, y1, x2, y2].every(Number.isFinite)) return null
    const maxV = Math.max(Math.abs(x1), Math.abs(y1), Math.abs(x2), Math.abs(y2))
    if (maxV > 1.25 && maxV <= 1005) {
      x1 /= 1000; y1 /= 1000; x2 /= 1000; y2 /= 1000
    } else if (maxV > 1005) {
      return null
    }
    const minX = clamp(Math.min(x1, x2), 0, 1)
    const minY = clamp(Math.min(y1, y2), 0, 1)
    const maxX = clamp(Math.max(x1, x2), 0, 1)
    const maxY = clamp(Math.max(y1, y2), 0, 1)
    const w = Math.max(0, maxX - minX)
    const h = Math.max(0, maxY - minY)
    if (w <= 0 || h <= 0) return null
    return [round4(minX), round4(minY), round4(w), round4(h)]
  }

  const raw = item.bbox
  if (!Array.isArray(raw) || raw.length < 4) return null
  const vals = raw.slice(0, 4).map(Number)
  if (!vals.every(Number.isFinite)) return null
  const [v0, v1, v2, v3] = vals
  const maxV = Math.max(Math.abs(v0), Math.abs(v1), Math.abs(v2), Math.abs(v3))
  if (maxV > 1.25 && maxV <= 1005) {
    // Handle 0..1000 coordinates emitted in bbox by VLM models.
    const isXyxy = v2 > v0 && v3 > v1 && (v0 + v2 > 1000 || v1 + v3 > 1000)
    const x1 = clamp(v0 / 1000, 0, 1)
    const y1 = clamp(v1 / 1000, 0, 1)
    const x2 = clamp((isXyxy ? v2 : v0 + v2) / 1000, 0, 1)
    const y2 = clamp((isXyxy ? v3 : v1 + v3) / 1000, 0, 1)
    const w = Math.max(0, x2 - x1)
    const h = Math.max(0, y2 - y1)
    if (w <= 0 || h <= 0) return null
    return [round4(x1), round4(y1), round4(w), round4(h)]
  }
  return normalizeBBox(raw)
}

function normalizeMultiGarmentItem(raw: unknown): DetectedMultiGarmentItem | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null
  const item = raw as Record<string, unknown>
  const bbox = normalizeBBoxFromItem(item)
  if (!bbox) return null

  const rawCategory = typeof item.category === 'string' ? item.category.trim().toLowerCase() : ''
  const rawSpecificType = typeof item.specificType === 'string' ? item.specificType.trim() : ''
  if (!rawCategory && !rawSpecificType) return null
  if (NON_GARMENT_OBJECT_RE.test(rawCategory)) return null

  const category = normalizeMultiGarmentCategory(rawCategory, rawSpecificType)
  if (category === 'clothing' && NON_GARMENT_OBJECT_RE.test(rawSpecificType.toLowerCase())) return null

  const rawDescription = typeof item.description === 'string' ? item.description.trim() : ''
  const specificType = rawSpecificType || (rawCategory && rawCategory !== category ? rawCategory : category)
  const section = resolveMultiGarmentSection(category, item.section, specificType, rawDescription)
  const color = normalizeCanonicalColor(item.color)
  const colorHex = normalizeColorHex(item.colorHex, color)
  const pattern = normalizePattern(item.pattern)
  const style = normalizeStyle(item.style)

  const material = normalizeMaterial(item.material)

  const description = rawDescription || `${color} ${specificType}`
  const parsedConfidence =
    typeof item.confidence === 'number'
      ? item.confidence
      : typeof item.confidence === 'string' && item.confidence.trim()
        ? Number(item.confidence)
        : NaN
  const confidence = Number.isFinite(parsedConfidence)
    ? clamp(parsedConfidence, 0, 1)
    : 0

  return {
    category,
    section,
    specificType,
    color,
    colorHex,
    pattern,
    material,
    style,
    description,
    confidence,
    bbox,
  }
}

class ClassificationUnavailableError extends Error {
  constructor() { super('ai_classification_unavailable'); this.name = 'ClassificationUnavailableError' }
}

interface VisionFallbackKeys {
  primaryProvider: 'nvidia' | 'cloudflare' | 'openrouter' | 'gemini' | 'openai'
  cloudflareAccountId: string | null
  cloudflareApiToken: string | null
  cloudflareVisionModel: string | null
  cloudflareProxyUrl: string | null
  cloudflareProxySecret: string | null
  openrouterKey: string | null
  openrouterModel: string | null
  geminiKey: string | null
  openaiKey: string | null
}

function isUsableApiKey(value: unknown): value is string {
  return typeof value === 'string' && value.trim().length >= 20
}

function isUsableCloudflareAccountId(value: unknown): value is string {
  return typeof value === 'string' && /^[a-f0-9]{32}$/i.test(value.trim())
}

function isUsableHttpsUrl(value: unknown): value is string {
  if (typeof value !== 'string') return false
  const trimmed = value.trim()
  return /^https:\/\/[^\s/$.?#].[^\s]*$/i.test(trimmed)
}

function normalizePrimaryVisionProvider(value: unknown): VisionFallbackKeys['primaryProvider'] {
  const raw = typeof value === 'string' ? value.trim().toLowerCase() : ''
  if (raw === 'cloudflare' || raw === 'openrouter' || raw === 'gemini' || raw === 'openai') {
    return raw
  }
  return 'nvidia'
}

function hasCloudflareDirectConfig(keys: VisionFallbackKeys): boolean {
  return Boolean(keys.cloudflareAccountId && keys.cloudflareApiToken)
}

function hasCloudflareProxyConfig(keys: VisionFallbackKeys): boolean {
  return Boolean(keys.cloudflareProxyUrl && keys.cloudflareProxySecret)
}

function hasAnyVisionFallbackKey(keys: VisionFallbackKeys): boolean {
  return Boolean(
    hasCloudflareProxyConfig(keys) ||
      hasCloudflareDirectConfig(keys) ||
      keys.openrouterKey ||
      keys.geminiKey ||
      keys.openaiKey,
  )
}

function convertMessagesToGeminiContents(messages: Array<{ role: string; content: unknown }>) {
  return messages.map((msg) => {
    const role = msg.role === 'assistant' ? 'model' : 'user'
    if (typeof msg.content === 'string') {
      return { role, parts: [{ text: msg.content }] }
    }
    if (Array.isArray(msg.content)) {
      const parts: Array<Record<string, unknown>> = []
      for (const part of msg.content) {
        if (!part || typeof part !== 'object') continue
        const p = part as Record<string, any>
        if (p.type === 'text' && typeof p.text === 'string') {
          parts.push({ text: p.text })
        } else if (p.type === 'image_url' && typeof p.image_url?.url === 'string') {
          const match = p.image_url.url.match(/^data:([^;,]+);base64,([\s\S]+)$/)
          if (match) {
            parts.push({
              inlineData: {
                mimeType: match[1].trim().toLowerCase() === 'image/jpg' ? 'image/jpeg' : match[1].trim().toLowerCase(),
                data: match[2].replace(/\s+/g, ''),
              },
            })
          }
        }
      }
      return { role, parts }
    }
    return { role, parts: [] }
  })
}

async function resolveVisionFallbackKeys(supabaseAdmin: any): Promise<VisionFallbackKeys> {
  const envPrimary = (Deno.env.get('VISION_PRIMARY_PROVIDER') || '').trim()
  const envCfAccount = (Deno.env.get('CLOUDFLARE_ACCOUNT_ID') || '').trim()
  const envCfToken = (Deno.env.get('CLOUDFLARE_API_TOKEN') || '').trim()
  const envCfModel = (Deno.env.get('CLOUDFLARE_VISION_MODEL') || '').trim()
  const envCfProxyUrl = (Deno.env.get('CLOUDFLARE_AI_PROXY_URL') || '').trim()
  const envCfProxySecret = (Deno.env.get('CLOUDFLARE_AI_PROXY_SECRET') || '').trim()
  const envOpenRouter = (Deno.env.get('OPENROUTER_API_KEY') || '').trim()
  const envOpenRouterModel = (Deno.env.get('OPENROUTER_VISION_MODEL') || '').trim()
  const envGemini = (Deno.env.get('GEMINI_API_KEY') || '').trim()
  const envOpenAi = (Deno.env.get('OPENAI_API_KEY') || '').trim()

  let primaryProvider = normalizePrimaryVisionProvider(envPrimary)
  let cloudflareAccountId = isUsableCloudflareAccountId(envCfAccount) ? envCfAccount : null
  let cloudflareApiToken = isUsableApiKey(envCfToken) ? envCfToken : null
  let cloudflareVisionModel = envCfModel.startsWith('@cf/') ? envCfModel : null
  let cloudflareProxyUrl = isUsableHttpsUrl(envCfProxyUrl) ? envCfProxyUrl.replace(/\/+$/, '') : null
  let cloudflareProxySecret = isUsableApiKey(envCfProxySecret) ? envCfProxySecret : null
  let openrouterKey = isUsableApiKey(envOpenRouter) ? envOpenRouter : null
  let openrouterModel = envOpenRouterModel.includes('/') ? envOpenRouterModel : null
  let geminiKey = isUsableApiKey(envGemini) ? envGemini : null
  let openaiKey = isUsableApiKey(envOpenAi) ? envOpenAi : null

  if (
    (!cloudflareAccountId ||
      !cloudflareApiToken ||
      !cloudflareProxyUrl ||
      !cloudflareProxySecret ||
      !openrouterKey ||
      !geminiKey ||
      !openaiKey ||
      !envPrimary) &&
    supabaseAdmin
  ) {
    const queries: Array<Promise<{ key: string; value: string | null }>> = []
    if (!envPrimary) {
      queries.push(
        readAppConfigValue(supabaseAdmin, 'vision_primary_provider').then((r) => ({ key: 'vision_primary_provider', value: r.value })),
      )
    }
    if (!cloudflareAccountId) {
      queries.push(
        readAppConfigValue(supabaseAdmin, 'cloudflare_account_id').then((r) => ({ key: 'cloudflare_account_id', value: r.value })),
      )
    }
    if (!cloudflareApiToken) {
      queries.push(
        readAppConfigValue(supabaseAdmin, 'cloudflare_api_token').then((r) => ({ key: 'cloudflare_api_token', value: r.value })),
      )
    }
    if (!cloudflareVisionModel) {
      queries.push(
        readAppConfigValue(supabaseAdmin, 'cloudflare_vision_model').then((r) => ({ key: 'cloudflare_vision_model', value: r.value })),
      )
    }
    if (!cloudflareProxyUrl) {
      queries.push(
        readAppConfigValue(supabaseAdmin, 'cloudflare_ai_proxy_url').then((r) => ({ key: 'cloudflare_ai_proxy_url', value: r.value })),
      )
    }
    if (!cloudflareProxySecret) {
      queries.push(
        readAppConfigValue(supabaseAdmin, 'cloudflare_ai_proxy_secret').then((r) => ({ key: 'cloudflare_ai_proxy_secret', value: r.value })),
      )
    }
    if (!openrouterKey) {
      queries.push(
        readAppConfigValue(supabaseAdmin, 'openrouter_api_key').then((r) => ({ key: 'openrouter_api_key', value: r.value })),
      )
    }
    if (!openrouterModel) {
      queries.push(
        readAppConfigValue(supabaseAdmin, 'openrouter_vision_model').then((r) => ({ key: 'openrouter_vision_model', value: r.value })),
      )
    }
    if (!geminiKey) {
      queries.push(
        readAppConfigValue(supabaseAdmin, 'gemini_api_key').then((r) => ({ key: 'gemini_api_key', value: r.value })),
        readAppConfigValue(supabaseAdmin, 'gemini_token').then((r) => ({ key: 'gemini_token', value: r.value })),
      )
    }
    if (!openaiKey) {
      queries.push(
        readAppConfigValue(supabaseAdmin, 'openai_api_key').then((r) => ({ key: 'openai_api_key', value: r.value })),
      )
    }
    const results = await Promise.all(queries)
    for (const r of results) {
      if (r.key === 'vision_primary_provider' && !envPrimary && r.value) {
        primaryProvider = normalizePrimaryVisionProvider(r.value)
      }
      if (r.key === 'cloudflare_account_id' && !cloudflareAccountId && isUsableCloudflareAccountId(r.value)) {
        cloudflareAccountId = r.value.trim()
      }
      if (r.key === 'cloudflare_api_token' && !cloudflareApiToken && isUsableApiKey(r.value)) {
        cloudflareApiToken = r.value.trim()
      }
      if (r.key === 'cloudflare_vision_model' && !cloudflareVisionModel && typeof r.value === 'string' && r.value.trim().startsWith('@cf/')) {
        cloudflareVisionModel = r.value.trim()
      }
      if (r.key === 'cloudflare_ai_proxy_url' && !cloudflareProxyUrl && isUsableHttpsUrl(r.value)) {
        cloudflareProxyUrl = r.value.trim().replace(/\/+$/, '')
      }
      if (r.key === 'cloudflare_ai_proxy_secret' && !cloudflareProxySecret && isUsableApiKey(r.value)) {
        cloudflareProxySecret = r.value.trim()
      }
      if (r.key === 'openrouter_api_key' && !openrouterKey && isUsableApiKey(r.value)) {
        openrouterKey = r.value.trim()
      }
      if (r.key === 'openrouter_vision_model' && !openrouterModel && typeof r.value === 'string' && r.value.trim().includes('/')) {
        openrouterModel = r.value.trim()
      }
      if ((r.key === 'gemini_api_key' || r.key === 'gemini_token') && !geminiKey && isUsableApiKey(r.value)) {
        geminiKey = r.value.trim()
      }
      if (r.key === 'openai_api_key' && !openaiKey && isUsableApiKey(r.value)) {
        openaiKey = r.value.trim()
      }
    }
  }
  return {
    primaryProvider,
    cloudflareAccountId,
    cloudflareApiToken,
    cloudflareVisionModel,
    cloudflareProxyUrl,
    cloudflareProxySecret,
    openrouterKey,
    openrouterModel,
    geminiKey,
    openaiKey,
  }
}

async function callCloudflareVisionFallback(
  keys: VisionFallbackKeys,
  messages: Array<{ role: string; content: unknown }>,
  maxTokens: number,
  parseContent: (content: string) => any,
  signal: AbortSignal,
): Promise<Record<string, unknown> | null> {
  const models = Array.from(
    new Set([
      ...(keys.cloudflareVisionModel ? [keys.cloudflareVisionModel] : []),
      ...CLOUDFLARE_VISION_MODELS,
    ]),
  )

  const tryEndpoint = async (
    url: string,
    headers: Record<string, string>,
    model: string,
    mode: 'proxy' | 'direct',
  ): Promise<Record<string, unknown> | null> => {
    const response = await fetch(url, {
      method: 'POST',
      signal,
      headers: {
        'Content-Type': 'application/json',
        Accept: 'application/json',
        ...headers,
      },
      body: JSON.stringify({
        model,
        messages,
        max_tokens: maxTokens,
        temperature: 0,
      }),
    })
    if (!response.ok) {
      let errorSnippet = ''
      if (typeof response.text === 'function') {
        errorSnippet = (await response.text().catch(() => '')).replace(/\s+/g, ' ').trim().slice(0, 240)
      } else {
        await response.body?.cancel?.().catch(() => {})
      }
      console.error(`Cloudflare (${mode}) vision (${model}) failed:`, response.status, errorSnippet || undefined)
      return null
    }
    const envelope = parseNvidiaResponseText(await response.text())
    let content = extractAssistantContentText(envelope)
    if (typeof content !== 'string' && envelope?.result) {
      content = extractAssistantContentText(envelope.result)
    }
    if (typeof content !== 'string' && typeof envelope?.result?.response === 'string') {
      content = envelope.result.response.trim()
    }
    if (typeof content !== 'string' && envelope?.result?.response && typeof envelope.result.response === 'object') {
      content = JSON.stringify(envelope.result.response)
    }
    if (typeof content !== 'string' || !content) return null
    const parsed = parseContent(content)
    return parsed && typeof parsed === 'object' && !Array.isArray(parsed)
      ? (parsed as Record<string, unknown>)
      : null
  }

  for (const model of models) {
    if (signal.aborted) break
    if (hasCloudflareProxyConfig(keys)) {
      const result = await tryEndpoint(
        `${keys.cloudflareProxyUrl}/`,
        { 'x-proxy-secret': keys.cloudflareProxySecret! },
        model,
        'proxy',
      ).catch(() => null)
      if (result) return result
    }
    if (signal.aborted) break
    if (hasCloudflareDirectConfig(keys)) {
      const result = await tryEndpoint(
        `https://api.cloudflare.com/client/v4/accounts/${keys.cloudflareAccountId}/ai/v1/chat/completions`,
        { Authorization: `Bearer ${keys.cloudflareApiToken!}` },
        model,
        'direct',
      ).catch(() => null)
      if (result) return result
    }
  }
  return null
}

async function callOpenAiVisionFallback(
  openaiKey: string,
  messages: Array<{ role: string; content: unknown }>,
  maxTokens: number,
  parseContent: (content: string) => any,
  signal: AbortSignal,
): Promise<Record<string, unknown> | null> {
  const envModel = (Deno.env.get('OPENAI_VISION_MODEL') || '').trim()
  const targetModel = /^gpt-/i.test(envModel) ? envModel : OPENAI_VISION_MODEL
  const response = await fetch(OPENAI_API_URL, {
    method: 'POST',
    signal,
    headers: {
      Authorization: `Bearer ${openaiKey}`,
      'Content-Type': 'application/json',
      Accept: 'application/json',
    },
    body: JSON.stringify({
      model: targetModel,
      messages,
      max_tokens: maxTokens,
      temperature: 0,
    }),
  })
  if (!response.ok) {
    let errorSnippet = ''
    if (typeof response.text === 'function') {
      errorSnippet = (await response.text().catch(() => '')).replace(/\s+/g, ' ').trim().slice(0, 240)
    } else {
      await response.body?.cancel?.().catch(() => {})
    }
    console.error('OpenAI vision fallback failed:', response.status, errorSnippet || undefined)
    return null
  }
  const envelope = parseNvidiaResponseText(await response.text())
  const content = extractAssistantContentText(envelope)
  if (typeof content !== 'string') return null
  const parsed = parseContent(content)
  return parsed && typeof parsed === 'object' && !Array.isArray(parsed)
    ? (parsed as Record<string, unknown>)
    : null
}

async function callOpenRouterVisionFallback(
  openrouterKey: string,
  messages: Array<{ role: string; content: unknown }>,
  maxTokens: number,
  parseContent: (content: string) => any,
  signal: AbortSignal,
  preferredModel?: string | null,
): Promise<Record<string, unknown> | null> {
  const envModel = (Deno.env.get('OPENROUTER_VISION_MODEL') || '').trim()
  const explicitModel =
    typeof preferredModel === 'string' && preferredModel.includes('/')
      ? preferredModel
      : envModel.includes('/')
        ? envModel
        : OPENROUTER_VISION_MODEL
  const models = Array.from(new Set([explicitModel, ...OPENROUTER_FALLBACK_VISION_MODELS]))
  for (const targetModel of models) {
    if (signal.aborted) break
    const response = await fetch(OPENROUTER_API_URL, {
      method: 'POST',
      signal,
      headers: {
        Authorization: `Bearer ${openrouterKey}`,
        'Content-Type': 'application/json',
        Accept: 'application/json',
        'HTTP-Referer': 'https://aiwardrobe.app',
        'X-Title': 'AIWardrobe-ai-process',
      },
      body: JSON.stringify({
        model: targetModel,
        messages,
        max_tokens: maxTokens,
        temperature: 0,
      }),
    })
    if (!response.ok) {
      let errorSnippet = ''
      if (typeof response.text === 'function') {
        errorSnippet = (await response.text().catch(() => '')).replace(/\s+/g, ' ').trim().slice(0, 240)
      } else {
        await response.body?.cancel?.().catch(() => {})
      }
      console.error(`OpenRouter vision fallback (${targetModel}) failed:`, response.status, errorSnippet || undefined)
      continue
    }
    const envelope = parseNvidiaResponseText(await response.text())
    const content = extractAssistantContentText(envelope)
    if (typeof content !== 'string') continue
    const parsed = parseContent(content)
    if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
      return parsed as Record<string, unknown>
    }
  }
  return null
}

async function callGeminiVisionFallback(
  geminiKey: string,
  messages: Array<{ role: string; content: unknown }>,
  maxTokens: number,
  parseContent: (content: string) => any,
  signal: AbortSignal,
): Promise<Record<string, unknown> | null> {
  const envModel = (Deno.env.get('GEMINI_VISION_MODEL') || '').trim()
  const targetModel = /^gemini-/i.test(envModel) ? envModel : GEMINI_VISION_MODEL
  const url = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(targetModel)}:generateContent`
  const response = await fetch(url, {
    method: 'POST',
    signal,
    headers: {
      'Content-Type': 'application/json',
      'x-goog-api-key': geminiKey,
    },
    body: JSON.stringify({
      contents: convertMessagesToGeminiContents(messages),
      generationConfig: {
        temperature: 0,
        maxOutputTokens: maxTokens,
        ...(/^gemini-2\.5-/i.test(targetModel) ? { thinkingConfig: { thinkingBudget: 0 } } : {}),
      },
    }),
  })
  if (!response.ok) {
    let errorSnippet = ''
    if (typeof response.text === 'function') {
      errorSnippet = (await response.text().catch(() => '')).replace(/\s+/g, ' ').trim().slice(0, 240)
    } else {
      await response.body?.cancel?.().catch(() => {})
    }
    console.error('Gemini vision fallback failed:', response.status, errorSnippet || undefined)
    return null
  }
  const payload = await response.json().catch(() => null)
  const parts = payload?.candidates?.[0]?.content?.parts
  const text = Array.isArray(parts)
    ? parts.map((p: any) => (typeof p?.text === 'string' ? p.text : '')).join('\n').trim()
    : ''
  if (!text) return null
  const parsed = parseContent(text)
  return parsed && typeof parsed === 'object' && !Array.isArray(parsed)
    ? (parsed as Record<string, unknown>)
    : null
}

async function callNvidiaVisionJson(
  nvidiaToken: string | null,
  messages: Array<{ role: string; content: unknown }>,
  maxTokens: number,
  parseContent: (content: string) => any = parseClassificationContent,
  getFallbackKeys?: () => Promise<VisionFallbackKeys>,
  primaryProviderHint?: VisionFallbackKeys['primaryProvider'],
): Promise<Record<string, unknown>> {
  const deadlineAt = Date.now() + VISION_TOTAL_BUDGET_MS
  const remainingBudgetMs = () => deadlineAt - Date.now()

  const runWithSubTimeout = async <T>(
    subTimeoutMs: number,
    fn: (signal: AbortSignal) => Promise<T>,
  ): Promise<T | null> => {
    const remaining = remainingBudgetMs()
    if (remaining <= 0) return null
    const budgetMs = Math.min(subTimeoutMs, remaining)
    const subController = new AbortController()
    const subTimer = setTimeout(() => subController.abort(), budgetMs)
    try {
      return await fn(subController.signal)
    } catch {
      return null
    } finally {
      clearTimeout(subTimer)
    }
  }

  const callOpenAiCompat = async (
    url: string,
    token: string,
    model: string,
    signal: AbortSignal,
    extraHeaders: Record<string, string> = {},
  ) => {
    const body = JSON.stringify({
      model,
      chat_template_kwargs: { enable_thinking: false },
      messages,
      max_tokens: maxTokens,
      temperature: 0,
    })
    return fetch(url, {
      method: 'POST',
      signal,
      headers: {
        Authorization: `Bearer ${token}`,
        'Content-Type': 'application/json',
        Accept: 'application/json',
        ...extraHeaders,
      },
      body,
    })
  }
  try {
    let sawScreeningOutage = false
    let canTrySecondaryNvidia = false
    let cachedFallbackKeys: VisionFallbackKeys | null = null
    const loadFallbackKeys = async (): Promise<VisionFallbackKeys> => {
      if (!cachedFallbackKeys) {
        cachedFallbackKeys = getFallbackKeys
          ? await getFallbackKeys().catch(() => ({
              primaryProvider: 'nvidia' as const,
              cloudflareAccountId: null,
              cloudflareApiToken: null,
              cloudflareVisionModel: null,
              cloudflareProxyUrl: null,
              cloudflareProxySecret: null,
              openrouterKey: null,
              openrouterModel: null,
              geminiKey: null,
              openaiKey: null,
            }))
          : {
              primaryProvider: 'nvidia' as const,
              cloudflareAccountId: null,
              cloudflareApiToken: null,
              cloudflareVisionModel: null,
              cloudflareProxyUrl: null,
              cloudflareProxySecret: null,
              openrouterKey: null,
              openrouterModel: null,
              geminiKey: null,
              openaiKey: null,
            }
      }
      return cachedFallbackKeys
    }

    let attemptedCloudflarePrimary = false
    const envPrimaryProvider = normalizePrimaryVisionProvider(
      Deno.env.get('VISION_PRIMARY_PROVIDER') || primaryProviderHint,
    )
    if (envPrimaryProvider === 'cloudflare' && getFallbackKeys && remainingBudgetMs() > 5_000) {
      const keys = await loadFallbackKeys()
      if (hasCloudflareProxyConfig(keys) || hasCloudflareDirectConfig(keys)) {
        attemptedCloudflarePrimary = true
        const cfPrimaryResult = await runWithSubTimeout(VISION_CLOUDFLARE_TIMEOUT_MS, (signal) =>
          callCloudflareVisionFallback(keys, messages, maxTokens, parseContent, signal),
        )
        if (cfPrimaryResult) return cfPrimaryResult
      }
    }

    if (nvidiaToken && remainingBudgetMs() > 0) {
      // Primary: NVIDIA Nemotron 3.5 Super VL 120B
      // (The previous Llama 3.2 endpoint returns provider HTTP 404.)
      for (let attempt = 0; attempt < 2; attempt++) {
        const remaining = remainingBudgetMs()
        if (remaining <= 0) break
        const subController = new AbortController()
        const subTimer = setTimeout(
          () => subController.abort(),
          Math.min(VISION_NVIDIA_PRIMARY_TIMEOUT_MS, remaining),
        )
        let response: Response
        try {
          response = await callOpenAiCompat(
            NVIDIA_API_URL,
            nvidiaToken,
            'nvidia/nemotron-3.5-super-vl-120b-a12b',
            subController.signal,
          )
        } catch {
          canTrySecondaryNvidia = true
          console.error(
            'NVIDIA classification request failed:',
            subController.signal.aborted ? 'timeout' : 'network_error',
          )
          clearTimeout(subTimer)
          break
        }

        try {
          if (!response.ok) {
            const isTransientGateway = response.status === 502 || response.status === 503 || response.status === 504
            if (isTransientGateway || response.status === 404) {
              canTrySecondaryNvidia = true
            }
            let errorSnippet = ''
            if (typeof response.text === 'function') {
              errorSnippet = (await response.text().catch(() => '')).replace(/\s+/g, ' ').trim().slice(0, 240)
            } else {
              await response.body?.cancel?.().catch(() => {})
            }
            if (response.status === 503 && /content safety screening is temporarily unavailable/i.test(errorSnippet)) {
              sawScreeningOutage = true
            }
            console.error(
              'NVIDIA classification request failed:',
              response.status,
              errorSnippet || undefined,
            )
            if (
              attempt === 0 &&
              isTransientGateway &&
              !sawScreeningOutage &&
              remainingBudgetMs() > 5_000
            ) {
              clearTimeout(subTimer)
              await sleep(350)
              if (remainingBudgetMs() <= 0) break
              continue
            }
            break
          }
          const envelope = parseNvidiaResponseText(await response.text())
          const content = extractAssistantContentText(envelope)
          if (typeof content !== 'string') {
            canTrySecondaryNvidia = true
            break
          }
          const parsed = parseContent(content)
          if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
            canTrySecondaryNvidia = true
            break
          }
          return parsed as Record<string, unknown>
        } catch {
          canTrySecondaryNvidia = true
          break
        } finally {
          clearTimeout(subTimer)
        }
      }

      // Secondary NVIDIA model only when failure is gateway/404/parse/timeout error and not the shared screening outage
      if (canTrySecondaryNvidia && !sawScreeningOutage && remainingBudgetMs() > 3_000) {
        for (const fallbackModel of NVIDIA_FALLBACK_VISION_MODELS) {
          if (remainingBudgetMs() <= 0) break
          const parsedFallback = await runWithSubTimeout(VISION_FALLBACK_TIMEOUT_MS, async (signal) => {
            const response = await callOpenAiCompat(NVIDIA_API_URL, nvidiaToken, fallbackModel, signal)
            if (!response.ok) {
              let errorSnippet = ''
              if (typeof response.text === 'function') {
                errorSnippet = (await response.text().catch(() => '')).replace(/\s+/g, ' ').trim().slice(0, 240)
              } else {
                await response.body?.cancel?.().catch(() => {})
              }
              console.error(`NVIDIA fallback (${fallbackModel}) failed:`, response.status, errorSnippet || undefined)
              return null
            }
            const envelope = parseNvidiaResponseText(await response.text())
            const content = extractAssistantContentText(envelope)
            if (typeof content !== 'string') return null
            const parsed = parseContent(content)
            return parsed && typeof parsed === 'object' && !Array.isArray(parsed)
              ? (parsed as Record<string, unknown>)
              : null
          })
          if (parsedFallback) return parsedFallback
        }
      }
    }

    // Cross-provider vision fallback (Cloudflare Workers AI -> OpenRouter -> Google Gemini -> OpenAI)
    if (getFallbackKeys && remainingBudgetMs() > 3_000) {
      const keys = await loadFallbackKeys()
      if (
        !attemptedCloudflarePrimary &&
        (hasCloudflareProxyConfig(keys) || hasCloudflareDirectConfig(keys)) &&
        remainingBudgetMs() > 3_000
      ) {
        const result = await runWithSubTimeout(VISION_CLOUDFLARE_TIMEOUT_MS, (signal) =>
          callCloudflareVisionFallback(keys, messages, maxTokens, parseContent, signal),
        )
        if (result) return result
      }
      if (keys.openrouterKey && remainingBudgetMs() > 3_000) {
        const result = await runWithSubTimeout(VISION_FALLBACK_TIMEOUT_MS, (signal) =>
          callOpenRouterVisionFallback(
            keys.openrouterKey!,
            messages,
            maxTokens,
            parseContent,
            signal,
            keys.openrouterModel,
          ),
        )
        if (result) return result
      }
      if (keys.geminiKey && remainingBudgetMs() > 3_000) {
        const result = await runWithSubTimeout(VISION_FALLBACK_TIMEOUT_MS, (signal) =>
          callGeminiVisionFallback(keys.geminiKey!, messages, maxTokens, parseContent, signal),
        )
        if (result) return result
      }
      if (keys.openaiKey && remainingBudgetMs() > 3_000) {
        const result = await runWithSubTimeout(VISION_FALLBACK_TIMEOUT_MS, (signal) =>
          callOpenAiVisionFallback(keys.openaiKey!, messages, maxTokens, parseContent, signal),
        )
        if (result) return result
      }
    }

    throw new ClassificationUnavailableError()
  } catch {
    throw new ClassificationUnavailableError()
  }
}

async function classifyClothingWithNvidia(
  nvidiaToken: string | null,
  imageDataUrl: string,
  getFallbackKeys?: () => Promise<VisionFallbackKeys>,
  primaryProviderHint?: VisionFallbackKeys['primaryProvider'],
): Promise<{
  classification: { category: string; section: string; confidence: number; attributes: { style: string; color: string; material: string | null; shoeType?: string } }
  description: string
}> {
  const parsed: any = await callNvidiaVisionJson(
    nvidiaToken,
    [
      { role: 'user', content: 'Classify a black casual leather belt. Return only the garment JSON object, without prose or Markdown.' },
      { role: 'assistant', content: '{"category":"belt","section":"accessories","style":"casual","color":"black","material":"leather","description":"A black leather belt."}' },
      {
        role: 'user',
        content: [
          { type: 'image_url', image_url: { url: imageDataUrl } },
          { type: 'text', text: buildClothingClassificationPrompt() },
        ],
      },
    ],
    300,
    parseClassificationContent,
    getFallbackKeys,
    primaryProviderHint,
  )
  const normalized = (value: unknown) => typeof value === 'string' ? value.trim().toLowerCase() : ''
  const category = normalized(parsed.category)
  const style = normalized(parsed.style)
  const color = normalized(parsed.color)
  if (!(CANONICAL_CATEGORIES as readonly string[]).includes(category) ||
      !(CANONICAL_STYLES as readonly string[]).includes(style) ||
      !(CANONICAL_COLORS as readonly string[]).includes(color) ||
      typeof parsed.description !== 'string' || !parsed.description.trim() ||
      (parsed.material != null && typeof parsed.material !== 'string') ||
      (parsed.confidence != null && (typeof parsed.confidence !== 'number' || !Number.isFinite(parsed.confidence) || parsed.confidence < 0 || parsed.confidence > 1))) {
    throw new ClassificationUnavailableError()
  }
  const footwear = ['shoes', 'sneakers', 'boots', 'sandals'].includes(category)
  const reportedShoeType = parsed.shoeType == null ? null : normalized(parsed.shoeType)
  const shoeType = reportedShoeType && !['null', 'none', 'unknown', 'unspecified'].includes(reportedShoeType) ? reportedShoeType : null
  const shoeTypes = ['penny_loafer', 'bit_loafer', 'tassel_loafer', 'driving_moccasin', 'boat_shoe', 'oxford', 'derby', 'sneaker', 'sandal', 'boot', 'other']
  if (shoeType != null && (!footwear || !shoeTypes.includes(shoeType) ||
      (category === 'sneakers' && !['sneaker', 'other'].includes(shoeType)) ||
      (category === 'boots' && !['boot', 'other'].includes(shoeType)) ||
      (category === 'sandals' && !['sandal', 'other'].includes(shoeType)))) throw new ClassificationUnavailableError()
  const knownMaterial = normalizeMaterial(parsed.material)
  return {
    classification: {
      category, section: mapCategoryToSection(category),
      // Zero denotes unknown confidence when the provider does not report it.
      confidence: parsed.confidence ?? 0,
      attributes: { style, color, material: knownMaterial, ...(shoeType ? { shoeType } : {}) },
    },
    description: parsed.description.trim(),
  }
}

async function detectMultipleGarmentsWithNvidia(
  nvidiaToken: string | null,
  imageDataUrl: string,
  getFallbackKeys?: () => Promise<VisionFallbackKeys>,
  primaryProviderHint?: VisionFallbackKeys['primaryProvider'],
): Promise<DetectedMultiGarmentItem[]> {
  const parsed = await callNvidiaVisionJson(
    nvidiaToken,
    [
      {
        role: 'user',
        content: 'Detect clothing items in an empty wooden closet shelf with bare hangers only. Return only valid JSON.',
      },
      {
        role: 'assistant',
        content: '{"items":[]}',
      },
      {
        role: 'user',
        content: [
          { type: 'image_url', image_url: { url: imageDataUrl } },
          { type: 'text', text: buildMultiGarmentDetectionPrompt() },
        ],
      },
    ],
    1400,
    parseMultiGarmentContent,
    getFallbackKeys,
    primaryProviderHint,
  )

  if (!Array.isArray(parsed.items)) {
    throw new ClassificationUnavailableError()
  }

  const normalizedItems: DetectedMultiGarmentItem[] = []
  for (const rawItem of parsed.items) {
    const normalized = normalizeMultiGarmentItem(rawItem)
    if (normalized) {
      normalizedItems.push(normalized)
    }
    if (normalizedItems.length >= 8) break
  }

  return normalizedItems
}

function estimateBorderBackground(
  data: Uint8ClampedArray,
  width: number,
  height: number,
): RgbColor {
  const rs: number[] = []
  const gs: number[] = []
  const bs: number[] = []
  const step = Math.max(1, Math.floor(Math.min(width, height) / 160))

  const sample = (x: number, y: number) => {
    const idx = (y * width + x) * 4
    if ((data[idx + 3] ?? 0) < 250) return
    rs.push(data[idx] ?? 255)
    gs.push(data[idx + 1] ?? 255)
    bs.push(data[idx + 2] ?? 255)
  }

  for (let x = 0; x < width; x += step) {
    sample(x, 0)
    if (height > 1) sample(x, height - 1)
  }
  for (let y = step; y < height - 1; y += step) {
    sample(0, y)
    if (width > 1) sample(width - 1, y)
  }

  const r = median(rs)
  const g = median(gs)
  const b = median(bs)
  return { r, g, b, brightness: getBrightness(r, g, b) }
}

function estimateBackgroundThreshold(
  data: Uint8ClampedArray,
  width: number,
  height: number,
  bg: RgbColor,
): number {
  const distances: number[] = []
  const step = Math.max(1, Math.floor(Math.min(width, height) / 180))

  const sample = (x: number, y: number) => {
    const idx = (y * width + x) * 4
    if ((data[idx + 3] ?? 0) < 250) return
    distances.push(colorDistance(data[idx] ?? 255, data[idx + 1] ?? 255, data[idx + 2] ?? 255, bg))
  }

  for (let x = 0; x < width; x += step) {
    sample(x, 0)
    if (height > 1) sample(x, height - 1)
  }
  for (let y = step; y < height - 1; y += step) {
    sample(0, y)
    if (width > 1) sample(width - 1, y)
  }

  const spread = median(distances)
  const baseThreshold = spread * 3
  const brightnessFloor = bg.brightness > 220 ? 42 : bg.brightness > 180 ? 36 : 28
  return clamp(Math.round(Math.max(baseThreshold, brightnessFloor)), 24, 72)
}

function isLikelyBackgroundPixel(
  data: Uint8ClampedArray,
  pixelIndex: number,
  bg: RgbColor,
  threshold: number,
): boolean {
  const idx = pixelIndex * 4
  const alpha = data[idx + 3] ?? 0
  if (alpha < 16) return true

  const r = data[idx] ?? 255
  const g = data[idx + 1] ?? 255
  const b = data[idx + 2] ?? 255
  const pixelBrightness = getBrightness(r, g, b)

  if (bg.brightness > 180 && pixelBrightness < bg.brightness - 65) {
    return false
  }

  return colorDistance(r, g, b, bg) <= threshold
}

function buildBackgroundMask(
  data: Uint8ClampedArray,
  width: number,
  height: number,
  bg: RgbColor,
  threshold: number,
): Uint8Array {
  const total = width * height
  const visited = new Uint8Array(total)
  const background = new Uint8Array(total)
  const queue = new Uint32Array(total)
  let head = 0
  let tail = 0

  const enqueue = (index: number) => {
    if (visited[index]) return
    visited[index] = 1
    if (!isLikelyBackgroundPixel(data, index, bg, threshold)) return
    background[index] = 1
    queue[tail++] = index
  }

  for (let x = 0; x < width; x++) {
    enqueue(x)
    if (height > 1) enqueue((height - 1) * width + x)
  }
  for (let y = 1; y < height - 1; y++) {
    enqueue(y * width)
    if (width > 1) enqueue(y * width + (width - 1))
  }

  while (head < tail) {
    const current = queue[head++]
    const x = current % width
    const y = Math.floor(current / width)

    if (x > 0) enqueue(current - 1)
    if (x < width - 1) enqueue(current + 1)
    if (y > 0) enqueue(current - width)
    if (y < height - 1) enqueue(current + width)
  }

  return background
}

type ComponentInfo = {
  id: number
  area: number
  sumX: number
  sumY: number
  minX: number
  maxX: number
  minY: number
  maxY: number
  sumBrightness: number
  brightPixels: number
}

function keepPrimaryForegroundComponents(
  data: Uint8ClampedArray,
  foreground: Uint8Array,
  width: number,
  height: number,
): Uint8Array {
  const total = width * height
  const visited = new Uint8Array(total)
  const componentMap = new Uint16Array(total)
  const queue = new Uint32Array(total)
  const components: ComponentInfo[] = []
  const minArea = Math.max(64, Math.floor(total * 0.00035))
  let nextId = 1

  for (let index = 0; index < total; index++) {
    if (!foreground[index] || visited[index]) continue

    let head = 0
    let tail = 0
    let area = 0
    let sumX = 0
    let sumY = 0
    let minX = width
    let maxX = 0
    let minY = height
    let maxY = 0
    let sumBrightness = 0
    let brightPixels = 0

    visited[index] = 1
    queue[tail++] = index

    while (head < tail) {
      const current = queue[head++]
      componentMap[current] = nextId

      const x = current % width
      const y = Math.floor(current / width)

      area += 1
      sumX += x
      sumY += y
      if (x < minX) minX = x
      if (x > maxX) maxX = x
      if (y < minY) minY = y
      if (y > maxY) maxY = y

      const pixelOffset = current * 4
      const brightness = getBrightness(
        data[pixelOffset] ?? 255,
        data[pixelOffset + 1] ?? 255,
        data[pixelOffset + 2] ?? 255,
      )
      sumBrightness += brightness
      if (brightness >= 220) brightPixels += 1

      const neighbors = [
        current - 1,
        current + 1,
        current - width,
        current + width,
        current - width - 1,
        current - width + 1,
        current + width - 1,
        current + width + 1,
      ]

      for (const neighbor of neighbors) {
        if (neighbor < 0 || neighbor >= total) continue

        const nx = neighbor % width
        const ny = Math.floor(neighbor / width)
        if (Math.abs(nx - x) > 1 || Math.abs(ny - y) > 1) continue
        if (!foreground[neighbor] || visited[neighbor]) continue

        visited[neighbor] = 1
        queue[tail++] = neighbor
      }
    }

    if (area >= minArea) {
      components.push({ id: nextId, area, sumX, sumY, minX, maxX, minY, maxY, sumBrightness, brightPixels })
    }

    nextId += 1
  }

  if (components.length === 0) return foreground

  const centerX = (width - 1) / 2
  const centerY = (height - 1) / 2

  const main = components.reduce((best, component) => {
    const cx = component.sumX / component.area
    const cy = component.sumY / component.area
    const dx = (cx - centerX) / Math.max(1, width / 2)
    const dy = (cy - centerY) / Math.max(1, height / 2)
    const distancePenalty = Math.sqrt(dx * dx + dy * dy)
    const score = component.area / (1 + distancePenalty * 1.4)

    if (!best || score > best.score) {
      return { component, score }
    }
    return best
  }, null as { component: ComponentInfo; score: number } | null)?.component

  if (!main) return foreground

  const mainCenterX = main.sumX / main.area
  const mainCenterY = main.sumY / main.area
  const mainWidth = main.maxX - main.minX + 1
  const mainHeight = main.maxY - main.minY + 1
  const margin = Math.round(Math.min(width, height) * 0.04) + 6
  const keepIds = new Set<number>([main.id])

  for (const component of components) {
    if (component.id === main.id) continue

    const cx = component.sumX / component.area
    const cy = component.sumY / component.area
    const areaRatio = component.area / main.area
    const widthSpan = component.maxX - component.minX + 1
    const heightSpan = component.maxY - component.minY + 1
    const aspectRatio = Math.max(widthSpan, heightSpan) / Math.max(1, Math.min(widthSpan, heightSpan))
    const meanBrightness = component.sumBrightness / component.area
    const brightPixelRatio = component.brightPixels / component.area
    const fillRatio = component.area / Math.max(1, widthSpan * heightSpan)
    const overlapsMainBounds = !(
      component.maxX < main.minX - margin ||
      component.minX > main.maxX + margin ||
      component.maxY < main.minY - margin ||
      component.minY > main.maxY + margin
    )
    const isCentral =
      cx > width * 0.1 &&
      cx < width * 0.9 &&
      cy > height * 0.08 &&
      cy < height * 0.92
    const dx = (cx - centerX) / Math.max(1, width / 2)
    const dy = (cy - centerY) / Math.max(1, height / 2)
    const centerDistance = Math.sqrt(dx * dx + dy * dy)
    const sitsLowerThanMainCore = cy > mainCenterY + mainHeight * 0.1
    const sitsRightOfMainCore = cx > mainCenterX + mainWidth * 0.08
    const suspiciousOverlay =
      meanBrightness > 150 &&
      brightPixelRatio > 0.34 &&
      aspectRatio > 1.25 &&
      fillRatio > 0.18 &&
      areaRatio < 0.18 &&
      (centerDistance > 0.18 || (sitsLowerThanMainCore && sitsRightOfMainCore))

    if (suspiciousOverlay) {
      continue
    }

    if (overlapsMainBounds || (areaRatio >= 0.12 && isCentral) || areaRatio >= 0.35) {
      keepIds.add(component.id)
    }
  }

  const filtered = new Uint8Array(total)
  for (let i = 0; i < total; i++) {
    if (foreground[i] && keepIds.has(componentMap[i])) {
      filtered[i] = 1
    }
  }
  return filtered
}

function getGroundingPrompts(category?: string, section?: string): Array<{ prompt: string; keywords: string[] }> {
  const c = (category || '').toLowerCase().trim()
  const s = (section || '').toLowerCase().trim()

  const prompts: Array<{ prompt: string; keywords: string[] }> = []

  if (c.includes('jacket') || c.includes('coat') || s === 'outerwear') {
    prompts.push({
      prompt: 'jacket, coat, puffer jacket, outerwear, clothing item',
      keywords: ['jacket', 'coat', 'puffer', 'outerwear', 'clothing'],
    })
  } else if (c.includes('dress') || s === 'dresses') {
    prompts.push({
      prompt: 'dress, outfit, clothing item',
      keywords: ['dress', 'outfit', 'clothing'],
    })
  } else if (c.includes('pant') || c.includes('jean') || c.includes('skirt') || c.includes('short') || s === 'bottoms') {
    prompts.push({
      prompt: 'pants, jeans, skirt, shorts, trousers, clothing item',
      keywords: ['pants', 'jeans', 'skirt', 'shorts', 'trousers', 'clothing'],
    })
  } else if (c.includes('shoe') || c.includes('sneaker') || c.includes('boot') || c.includes('sandal') || s === 'shoes') {
    prompts.push({
      prompt: 'shoe, sneaker, boot, sandal, footwear',
      keywords: ['shoe', 'sneaker', 'boot', 'sandal', 'footwear'],
    })
  } else if (c.includes('bag') || c.includes('hat') || c.includes('scarf') || s === 'accessories') {
    prompts.push({
      prompt: 'bag, hat, scarf, accessory, clothing item',
      keywords: ['bag', 'hat', 'scarf', 'accessory', 'clothing'],
    })
  } else if (c || s === 'tops') {
    prompts.push({
      prompt: 'shirt, t-shirt, blouse, sweater, hoodie, top, clothing item',
      keywords: ['shirt', 't-shirt', 'blouse', 'sweater', 'hoodie', 'top', 'clothing'],
    })
  }

  prompts.push(
    {
      prompt: 'clothing item, garment, apparel',
      keywords: ['clothing', 'garment', 'apparel'],
    },
    {
      prompt: 'jacket, coat, shirt, pants, dress, skirt, jeans, shoes, bag, hat',
      keywords: ['jacket', 'coat', 'shirt', 'pants', 'dress', 'skirt', 'jeans', 'shoes', 'bag', 'hat'],
    },
  )

  return prompts
}

function getOverlayGroundingPrompts(): Array<{ prompt: string; keywords: string[] }> {
  return [
    {
      prompt: 'price tag, sale badge, discount label, sticker, product label',
      keywords: ['price', 'sale', 'discount', 'label', 'sticker', 'tag'],
    },
    {
      prompt: 'hanging tag, clothing tag, product tag, retail label',
      keywords: ['tag', 'label', 'retail'],
    },
    {
      prompt: 'text label, price label, badge, sticker',
      keywords: ['text', 'label', 'badge', 'sticker'],
    },
  ]
}

function getIntersectionArea(a: DetectionBox, b: DetectionBox): number {
  const x1 = Math.max(a.x, b.x)
  const y1 = Math.max(a.y, b.y)
  const x2 = Math.min(a.x + a.width, b.x + b.width)
  const y2 = Math.min(a.y + a.height, b.y + b.height)
  return Math.max(0, x2 - x1) * Math.max(0, y2 - y1)
}

function isNearGarmentBox(a: DetectionBox, b: DetectionBox, margin: number): boolean {
  return !(
    a.x + a.width < b.x - margin ||
    a.x > b.x + b.width + margin ||
    a.y + a.height < b.y - margin ||
    a.y > b.y + b.height + margin
  )
}

function getDetectionBoxes(
  response: any,
  preferredKeywords: string[],
): Array<DetectionBox & { score: number }> {
  const content = response?.choices?.[0]?.message?.content
  const frameWidth = Number(content?.frameWidth || 0)
  const frameHeight = Number(content?.frameHeight || 0)
  const frameArea = Math.max(frameWidth * frameHeight, 1)
  const groups = Array.isArray(content?.boundingBoxes) ? content.boundingBoxes : []

  const detections: Array<DetectionBox & { score: number }> = []

  for (const group of groups) {
    const phrase = String(group?.phrase || '').toLowerCase()
    const bboxes = Array.isArray(group?.bboxes) ? group.bboxes : []
    const confidences = Array.isArray(group?.confidence) ? group.confidence : []

    for (let i = 0; i < bboxes.length; i++) {
      const bbox = bboxes[i]
      if (!Array.isArray(bbox) || bbox.length < 4) continue

      const [x, y, width, height] = bbox.map((value: unknown) => Number(value))
      if (![x, y, width, height].every(Number.isFinite)) continue
      if (width <= 0 || height <= 0) continue

      const confidence = Number(confidences[i] ?? 0)
      const areaRatio = (width * height) / frameArea
      const keywordMatch = preferredKeywords.some((keyword) => phrase.includes(keyword))
      const score = confidence * 2 + areaRatio * 3 + (keywordMatch ? 1.25 : 0)

      detections.push({
        x,
        y,
        width,
        height,
        confidence,
        phrase,
        score,
      })
    }
  }

  detections.sort((a, b) => b.score - a.score)
  return detections
}

function selectBestDetectionBox(
  response: any,
  preferredKeywords: string[],
): DetectionBox | null {
  const detections = getDetectionBoxes(response, preferredKeywords)
  if (detections.length === 0) return null

  const { score: _score, ...best } = detections[0]
  return best
}

function dedupeDetectionBoxes(boxes: DetectionBox[]): DetectionBox[] {
  const deduped: DetectionBox[] = []

  for (const box of boxes.sort((a, b) => b.confidence - a.confidence)) {
    const overlapsExisting = deduped.some((existing) => {
      const intersection = getIntersectionArea(existing, box)
      const minArea = Math.min(existing.width * existing.height, box.width * box.height)
      return minArea > 0 && intersection / minArea > 0.55
    })

    if (!overlapsExisting) {
      deduped.push(box)
    }
  }

  return deduped
}

async function fetchNvidiaGroundingDino(
  nvidiaToken: string,
  imageDataUrl: string,
  prompt: string,
): Promise<any | null> {
  const payload = {
    model: 'Grounding-Dino',
    messages: [
      {
        role: 'user',
        content: [
          { type: 'text', text: prompt },
          { type: 'media_url', media_url: { url: imageDataUrl } },
        ],
      },
    ],
    threshold: 0.22,
  }

  const response = await fetch(NVIDIA_GROUNDING_DINO_URL, {
    method: 'POST',
    headers: {
      Authorization: `Bearer ${nvidiaToken}`,
      'Content-Type': 'application/json',
      Accept: 'application/json',
    },
    body: JSON.stringify(payload),
  })

  if (response.status === 200) {
    return await response.json()
  }

  if (response.status !== 202) {
    const body = await response.text()
    console.warn('NVIDIA Grounding DINO failed:', response.status, body.slice(0, 300))
    return null
  }

  const requestId = response.headers.get('NVCF-REQID')
  if (!requestId) {
    console.warn('NVIDIA Grounding DINO returned 202 without request id')
    return null
  }

  for (let attempt = 0; attempt < 8; attempt++) {
    await sleep(1200)

    const pollResponse = await fetch(`${NVIDIA_STATUS_URL}/${requestId}`, {
      headers: {
        Authorization: `Bearer ${nvidiaToken}`,
        Accept: 'application/json',
      },
    })

    if (pollResponse.status === 202) {
      continue
    }

    if (!pollResponse.ok) {
      const body = await pollResponse.text()
      console.warn('NVIDIA Grounding DINO polling failed:', pollResponse.status, body.slice(0, 300))
      return null
    }

    return await pollResponse.json()
  }

  console.warn('NVIDIA Grounding DINO polling timed out')
  return null
}

async function detectGarmentBoxWithNvidia(
  nvidiaToken: string,
  imageDataUrl: string,
  category?: string,
  section?: string,
): Promise<DetectionBox | null> {
  const prompts = getGroundingPrompts(category, section)

  for (const candidate of prompts) {
    const response = await fetchNvidiaGroundingDino(nvidiaToken, imageDataUrl, candidate.prompt)
    const detection = selectBestDetectionBox(response, candidate.keywords)
    if (detection) {
      console.log('NVIDIA Grounding DINO detection:', {
        prompt: candidate.prompt,
        phrase: detection.phrase,
        confidence: detection.confidence,
        box: [detection.x, detection.y, detection.width, detection.height],
      })
      return detection
    }
  }

  return null
}

async function detectOverlayBoxesWithNvidia(
  nvidiaToken: string,
  imageDataUrl: string,
  garmentBox?: DetectionBox | null,
): Promise<DetectionBox[]> {
  const prompts = getOverlayGroundingPrompts()
  const overlayBoxes: DetectionBox[] = []

  for (const candidate of prompts) {
    const response = await fetchNvidiaGroundingDino(nvidiaToken, imageDataUrl, candidate.prompt)
    const detections = getDetectionBoxes(response, candidate.keywords)

    for (const detection of detections) {
      const area = detection.width * detection.height
      const aspectRatio = Math.max(detection.width, detection.height) / Math.max(1, Math.min(detection.width, detection.height))
      const overlapsGarment = garmentBox ? getIntersectionArea(detection, garmentBox) > 0 : true
      const nearGarment = garmentBox ? isNearGarmentBox(detection, garmentBox, 120) : true
      const isReasonableSize = area >= 300 && area <= 120000
      const isLabelLike = aspectRatio >= 0.5 && aspectRatio <= 5

      if ((overlapsGarment || nearGarment) && isReasonableSize && isLabelLike) {
        overlayBoxes.push(detection)
      }
    }
  }

  return dedupeDetectionBoxes(overlayBoxes)
}

function expandDetectionBox(
  box: DetectionBox,
  imageWidth: number,
  imageHeight: number,
  mode: 'classification' | 'cutout' | 'overlay' = 'cutout',
): DetectionBox {
  const horizontalFactor = mode === 'classification' ? 0.12 : mode === 'overlay' ? 0.06 : 0.08
  const topFactor = mode === 'classification' ? 0.12 : mode === 'overlay' ? 0.06 : 0.08
  const bottomFactor = mode === 'classification' ? 0.08 : mode === 'overlay' ? 0.06 : 0.02
  const minHorizontalPad = mode === 'classification' ? 14 : mode === 'overlay' ? 6 : 12
  const minTopPad = mode === 'classification' ? 16 : mode === 'overlay' ? 6 : 12
  const minBottomPad = mode === 'classification' ? 10 : mode === 'overlay' ? 6 : 4
  const padLeft = Math.max(minHorizontalPad, Math.round(box.width * horizontalFactor))
  const padRight = Math.max(minHorizontalPad, Math.round(box.width * horizontalFactor))
  const padTop = Math.max(minTopPad, Math.round(box.height * topFactor))
  const padBottom = Math.max(minBottomPad, Math.round(box.height * bottomFactor))
  const x = clamp(Math.floor(box.x - padLeft), 0, Math.max(0, imageWidth - 1))
  const y = clamp(Math.floor(box.y - padTop), 0, Math.max(0, imageHeight - 1))
  const maxWidth = imageWidth - x
  const maxHeight = imageHeight - y
  const width = clamp(Math.ceil(box.width + padLeft + padRight), 1, maxWidth)
  const height = clamp(Math.ceil(box.height + padTop + padBottom), 1, maxHeight)

  return { ...box, x, y, width, height }
}

function extractRgbaRegion(
  decoded: DecodedImage,
  x: number,
  y: number,
  width: number,
  height: number,
): Uint8ClampedArray {
  const cropped = new Uint8ClampedArray(width * height * 4)
  const rowBytes = width * 4
  for (let row = 0; row < height; row++) {
    const srcStart = ((y + row) * decoded.width + x) * 4
    cropped.set(decoded.data.subarray(srcStart, srcStart + rowBytes), row * rowBytes)
  }
  return cropped
}

function downscaleRgbaBilinear(
  src: Uint8ClampedArray,
  srcW: number,
  srcH: number,
  dstW: number,
  dstH: number,
): Uint8ClampedArray {
  const dst = new Uint8ClampedArray(dstW * dstH * 4)
  const scaleX = srcW / dstW
  const scaleY = srcH / dstH
  for (let y = 0; y < dstH; y++) {
    const fy = (y + 0.5) * scaleY - 0.5
    const y0 = clamp(Math.floor(fy), 0, srcH - 1)
    const y1 = Math.min(srcH - 1, y0 + 1)
    const wy = clamp(fy - y0, 0, 1)
    const row0 = y0 * srcW
    const row1 = y1 * srcW
    const dstRow = y * dstW
    for (let x = 0; x < dstW; x++) {
      const fx = (x + 0.5) * scaleX - 0.5
      const x0 = clamp(Math.floor(fx), 0, srcW - 1)
      const x1 = Math.min(srcW - 1, x0 + 1)
      const wx = clamp(fx - x0, 0, 1)
      const i00 = (row0 + x0) * 4
      const i10 = (row0 + x1) * 4
      const i01 = (row1 + x0) * 4
      const i11 = (row1 + x1) * 4
      const w00 = (1 - wx) * (1 - wy)
      const w10 = wx * (1 - wy)
      const w01 = (1 - wx) * wy
      const w11 = wx * wy
      const outIdx = (dstRow + x) * 4
      dst[outIdx] = Math.round(src[i00] * w00 + src[i10] * w10 + src[i01] * w01 + src[i11] * w11)
      dst[outIdx + 1] = Math.round(src[i00 + 1] * w00 + src[i10 + 1] * w10 + src[i01 + 1] * w01 + src[i11 + 1] * w11)
      dst[outIdx + 2] = Math.round(src[i00 + 2] * w00 + src[i10 + 2] * w10 + src[i01 + 2] * w01 + src[i11 + 2] * w11)
      dst[outIdx + 3] = 255
    }
  }
  return dst
}

function cropDecodedImageToJpegDataUrl(
  decoded: DecodedImage,
  bbox: MultiGarmentBBox,
  quality = 80,
  maxEdge = MAX_MULTI_GARMENT_CROP_EDGE,
): string {
  const [nx, ny, nw, nh] = bbox
  const rawX = nx * decoded.width
  const rawY = ny * decoded.height
  const rawW = nw * decoded.width
  const rawH = nh * decoded.height
  const padX = rawW * 0.06
  const padY = rawH * 0.06

  let x1 = clamp(Math.floor(rawX - padX), 0, Math.max(0, decoded.width - 1))
  let y1 = clamp(Math.floor(rawY - padY), 0, Math.max(0, decoded.height - 1))
  let x2 = clamp(Math.ceil(rawX + rawW + padX), x1 + 1, decoded.width)
  let y2 = clamp(Math.ceil(rawY + rawH + padY), y1 + 1, decoded.height)

  const minW = Math.min(decoded.width, 32)
  if (x2 - x1 < minW) {
    const cx = (x1 + x2) / 2
    x1 = clamp(Math.floor(cx - minW / 2), 0, decoded.width - minW)
    x2 = x1 + minW
  }
  const minH = Math.min(decoded.height, 32)
  if (y2 - y1 < minH) {
    const cy = (y1 + y2) / 2
    y1 = clamp(Math.floor(cy - minH / 2), 0, decoded.height - minH)
    y2 = y1 + minH
  }

  let cropWidth = x2 - x1
  let cropHeight = y2 - y1
  let cropped = extractRgbaRegion(decoded, x1, y1, cropWidth, cropHeight)
  if (decoded.mime === 'image/png') {
    for (let i = 0; i < cropped.length; i += 4) {
      const alpha = cropped[i + 3]
      if (alpha < 255) {
        const inv = 255 - alpha
        cropped[i] = Math.round((cropped[i] * alpha + 255 * inv) / 255)
        cropped[i + 1] = Math.round((cropped[i + 1] * alpha + 255 * inv) / 255)
        cropped[i + 2] = Math.round((cropped[i + 2] * alpha + 255 * inv) / 255)
        cropped[i + 3] = 255
      }
    }
  }
  const longestEdge = Math.max(cropWidth, cropHeight)
  if (maxEdge > 0 && longestEdge > maxEdge) {
    const scale = maxEdge / longestEdge
    const targetW = Math.max(1, Math.round(cropWidth * scale))
    const targetH = Math.max(1, Math.round(cropHeight * scale))
    cropped = downscaleRgbaBilinear(cropped, cropWidth, cropHeight, targetW, targetH)
    cropWidth = targetW
    cropHeight = targetH
  }
  const encoded = jpeg.encode({ data: cropped, width: cropWidth, height: cropHeight }, quality)
  const jpegBytes = encoded.data instanceof Uint8Array ? encoded.data : new Uint8Array(encoded.data)
  return `data:image/jpeg;base64,${bytesToBase64(jpegBytes)}`
}

async function cropImageToDetectionBox(image: string, box?: DetectionBox | null): Promise<string | null> {
  try {
    if (!box) {
      return null
    }

    const decoded = decodeImageDataUrl(image)
    const cropBox = expandDetectionBox(box, decoded.width, decoded.height, 'classification')
    const cropped = extractRgbaRegion(decoded, cropBox.x, cropBox.y, cropBox.width, cropBox.height)

    return encodePngDataUrl(cropBox.width, cropBox.height, cropped)
  } catch (error) {
    console.warn('Crop image to detection box failed:', error)
    return null
  }
}

function isInsideDetectionBox(x: number, y: number, box: DetectionBox): boolean {
  return x >= box.x && x < box.x + box.width && y >= box.y && y < box.y + box.height
}

type LocalCutoutResult = {
  dataUrl: string | null
  error: string | null
}

async function createLocalStudioCutout(
  image: string,
  focusBox?: DetectionBox | null,
  overlayBoxes: DetectionBox[] = [],
): Promise<LocalCutoutResult> {
  try {
    const decoded = decodeImageDataUrl(image)
    const imageWidth = decoded.width
    const imageHeight = decoded.height
    const focusRegion = focusBox
      ? expandDetectionBox(focusBox, imageWidth, imageHeight, 'cutout')
      : null
    const overlayRegions = overlayBoxes.map((box) => expandDetectionBox(box, imageWidth, imageHeight, 'overlay'))
    const width = imageWidth
    const height = imageHeight
    const data = new Uint8ClampedArray(decoded.data)
    const bg = estimateBorderBackground(data, width, height)
    const threshold = estimateBackgroundThreshold(data, width, height, bg)
    const background = buildBackgroundMask(data, width, height, bg, threshold)
    const foreground = new Uint8Array(width * height)

    for (let i = 0; i < foreground.length; i++) {
      foreground[i] = background[i] ? 0 : 1
    }

    const filteredForeground = keepPrimaryForegroundComponents(data, foreground, width, height)

    for (let i = 0; i < filteredForeground.length; i++) {
      const x = i % width
      const y = Math.floor(i / width)
      const outsideFocusRegion = focusRegion
        ? (
          x < focusRegion.x ||
          x >= focusRegion.x + focusRegion.width ||
          y < focusRegion.y ||
          y >= focusRegion.y + focusRegion.height
        )
        : false
      const insideOverlayRegion = overlayRegions.some((box) => isInsideDetectionBox(x, y, box))

      if (!filteredForeground[i] || outsideFocusRegion || insideOverlayRegion) {
        data[i * 4 + 3] = 0
      }
    }

    return {
      dataUrl: encodePngDataUrl(width, height, data),
      error: null,
    }
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error)
    console.warn('Local studio cutout failed:', message)
    return {
      dataUrl: null,
      error: message,
    }
  }
}

/**
 * Validate a single base64 frame (optional `data:image/...;base64,` prefix) and
 * compute its decoded byte length in a single zero-copy pass to avoid duplicating
 * multi-megabyte strings under Edge Function / test worker heap limits.
 */
function validateAndEstimateFrameBytes(frame: unknown): number | null {
  if (typeof frame !== 'string' || frame.length === 0 || frame.length > 8_000_000) {
    return null
  }
  let start = 0
  if (
    frame.length >= 5 &&
    (frame.charCodeAt(0) | 32) === 100 &&
    (frame.charCodeAt(1) | 32) === 97 &&
    (frame.charCodeAt(2) | 32) === 116 &&
    (frame.charCodeAt(3) | 32) === 97 &&
    frame.charCodeAt(4) === 58
  ) {
    const commaIdx = frame.indexOf(',')
    if (commaIdx === -1 || commaIdx > 256) return null
    const header = frame.slice(0, commaIdx + 1)
    if (!/^data:image\/[a-z0-9.+-]+(?:;[^;,]+)*;base64,$/i.test(header)) {
      return null
    }
    start = commaIdx + 1
  }
  let nonWsLen = 0
  let padding = 0
  let seenPadding = false
  for (let i = start; i < frame.length; i++) {
    const code = frame.charCodeAt(i)
    if (code === 10 || code === 13) continue
    if (code === 61) {
      seenPadding = true
      padding++
      if (padding > 2) return null
    } else {
      if (seenPadding) return null
      const isBase64Char =
        (code >= 65 && code <= 90) ||
        (code >= 97 && code <= 122) ||
        (code >= 48 && code <= 57) ||
        code === 43 ||
        code === 47
      if (!isBase64Char) return null
    }
    nonWsLen++
  }
  if (nonWsLen === 0 || nonWsLen % 4 === 1) return null
  if (padding > 0 && nonWsLen % 4 !== 0) return null
  return Math.floor((nonWsLen * 3) / 4) - padding
}

function isValidFrameString(frame: unknown): frame is string {
  return validateAndEstimateFrameBytes(frame) !== null
}

async function mapWithConcurrency<T, R>(
  items: T[],
  concurrency: number,
  worker: (item: T, index: number) => Promise<R>,
): Promise<R[]> {
  if (items.length === 0) return []
  const results = new Array<R>(items.length)
  let nextIndex = 0
  let failed = false
  const workerCount = Math.min(Math.max(1, concurrency), items.length)

  await Promise.all(
    Array.from({ length: workerCount }, async () => {
      while (!failed && nextIndex < items.length) {
        const currentIndex = nextIndex++
        try {
          results[currentIndex] = await worker(items[currentIndex], currentIndex)
        } catch (error) {
          failed = true
          throw error
        }
      }
    }),
  )

  return results
}

serve(async (req) => {
  // Handle CORS preflight
  if (req.method === 'OPTIONS') {
    return new Response('ok', { headers: corsHeaders })
  }

  try {
    let body: any
    try {
      body = await req.json()
    } catch {
      return jsonResponse({ error: 'Invalid JSON' }, 400)
    }
    if (!body || typeof body !== 'object' || Array.isArray(body)) {
      return jsonResponse({ error: 'Invalid JSON' }, 400)
    }

    const operation: any = body.operation
    if (!ALLOWED_OPERATIONS.has(operation)) {
      return jsonResponse({ error: 'Invalid operation' }, 400)
    }

    const frames = body?.frames
    const isVideoBatch = operation === 'classify_frames'
    const isMultiGarmentBatch = operation === 'digitize_wardrobe_frames'
    const isEnhancePhoto = operation === 'enhance_photo'
    let validatedEnhanceInput: ValidatedEnhancePhotoInput | null = null
    let image = ''

    if (isMultiGarmentBatch) {
      const timestampsMs = body?.timestampsMs
      let hasValidFrames =
        Array.isArray(frames) &&
        frames.length >= 1 &&
        frames.length <= 8
      let totalBatchBytes = 0
      if (hasValidFrames) {
        for (const frame of frames as unknown[]) {
          const frameBytes = validateAndEstimateFrameBytes(frame)
          if (frameBytes === null) {
            hasValidFrames = false
            break
          }
          totalBatchBytes += frameBytes
        }
      }
      const hasValidTimestamps =
        timestampsMs === undefined ||
        (Array.isArray(timestampsMs) &&
          timestampsMs.length === frames?.length &&
          timestampsMs.every((t: unknown) => typeof t === 'number' && Number.isFinite(t) && t >= 0))

      if (
        body?.image !== undefined ||
        !hasValidFrames ||
        !hasValidTimestamps ||
        totalBatchBytes > MAX_MULTI_GARMENT_BATCH_BYTES
      ) {
        return new Response(
          JSON.stringify({ error: 'Invalid wardrobe digitization frame batch' }),
          { status: 400, headers: { ...corsHeaders, 'Content-Type': 'application/json' } }
        )
      }
    } else if (isVideoBatch) {
      if (
        !Array.isArray(frames) ||
        frames.length < 1 ||
        frames.length > 3 ||
        frames.some((frame: unknown) => typeof frame !== 'string' || !frame.trim())
      ) {
        return jsonResponse({ error: 'Provide one to three video frames' }, 400)
      }
      const totalFrameBytes = frames.reduce(
        (total: number, frame: string) => total + (stripDataUri(frame).length * 3) / 4,
        0,
      )
      if (totalFrameBytes > MAX_IMAGE_BYTES) {
        return jsonResponse({ error: 'Image too large. Max 10MB.' }, 400)
      }
      image = frames[0]
    } else if (isEnhancePhoto) {
      if (
        (body.image !== undefined && typeof body.image !== 'string') ||
        (body.imageBase64 !== undefined && typeof body.imageBase64 !== 'string')
      ) {
        return jsonResponse({ error: 'Image is required' }, 400)
      }
      const candidateImage =
        typeof body.imageBase64 === 'string' && body.imageBase64.trim()
          ? body.imageBase64
          : typeof body.image === 'string'
            ? body.image
            : ''
      if (!candidateImage.trim()) {
        return jsonResponse({ error: 'Image is required' }, 400)
      }
      const validation = validateEnhancePhotoRequest(body, candidateImage)
      if (!validation.ok) {
        return jsonResponse({ error: validation.error }, 400)
      }
      validatedEnhanceInput = validation.value
    } else {
      if (typeof body?.image !== 'string' || !body.image.trim()) {
        return jsonResponse({ error: 'Image is required' }, 400)
      }
      image = body.image
      const base64Data = stripDataUri(image)
      const imageSizeBytes = (base64Data.length * 3) / 4
      if (imageSizeBytes > MAX_IMAGE_BYTES) {
        return jsonResponse({ error: 'Image too large. Max 10MB.' }, 400)
      }
    }

    const rateLimitResponse = await enforceRateLimit(req, { feature: 'ai-process', limit: 20, headers: corsHeaders })
    if (rateLimitResponse) return rateLimitResponse

    if (isEnhancePhoto && validatedEnhanceInput) {
      try {
        return await handleEnhancePhoto(validatedEnhanceInput)
      } catch {
        return jsonResponse({ success: false, error: 'enhance_unavailable' }, 503)
      }
    }

    // Create Supabase client with service role (admin access)
    // Using SB_URL and SB_SERVICE_KEY instead of SUPABASE_ prefix (reserved by Supabase)
    const supabaseAdmin = createClient(
      Deno.env.get('SB_URL') ?? Deno.env.get('SUPABASE_URL') ?? '',
      Deno.env.get('SB_SERVICE_KEY') ?? Deno.env.get('SUPABASE_SERVICE_ROLE_KEY') ?? ''
    )

    // Only fetch replicate_token for legacy operations that actually use Replicate.
    const needsReplicateToken = operation === 'all' || operation === 'remove_bg'
    const [nvidiaConfigRes, primaryProviderRes, replicateConfigRes] = await Promise.all([
      supabaseAdmin.from('app_config').select('value').eq('key', 'nvidia_token').single(),
      readAppConfigValue(supabaseAdmin, 'vision_primary_provider'),
      needsReplicateToken
        ? supabaseAdmin.from('app_config').select('value').eq('key', 'replicate_token').single()
        : Promise.resolve(null),
    ])

    const nvidiaConfig = nvidiaConfigRes?.data
    const nvidiaError = nvidiaConfigRes?.error
    const replicateConfig = replicateConfigRes?.data
    const VISION_PRIMARY_PROVIDER = normalizePrimaryVisionProvider(
      Deno.env.get('VISION_PRIMARY_PROVIDER') || primaryProviderRes?.value,
    )

    console.log('NVIDIA config loaded:', { hasValue: !!nvidiaConfig?.value, hasError: !!nvidiaError })

    const NVIDIA_TOKEN = nvidiaConfig?.value ?? null
    const REPLICATE_TOKEN = replicateConfig?.value

    let cachedFallbackKeysPromise: Promise<VisionFallbackKeys> | null = null
    const getVisionFallbackKeys = () => {
      if (!cachedFallbackKeysPromise) {
        cachedFallbackKeysPromise = resolveVisionFallbackKeys(supabaseAdmin)
      }
      return cachedFallbackKeysPromise
    }

    console.log('Tokens loaded:', { hasNvidia: !!NVIDIA_TOKEN, hasReplicate: !!REPLICATE_TOKEN })

    if (!NVIDIA_TOKEN) {
      const fallbackKeys = await getVisionFallbackKeys()
      if (!hasAnyVisionFallbackKey(fallbackKeys)) {
        console.error('NVIDIA token missing from app_config and no vision fallback configured')
        return jsonResponse(
          { error: 'NVIDIA API key not configured. Add to app_config table with key "nvidia_token"' },
          500,
        )
      }
    }

    // One admitted video scan, bounded provider work. Never expose a partial
    // batch as complete when a later frame fails classification.
    if (isVideoBatch) {
      const frameResults = []
      for (let frameIndex = 0; frameIndex < frames.length; frameIndex++) {
        const frame = frames[frameIndex]
        const imageUrl = frame.startsWith('data:') ? frame : `data:image/jpeg;base64,${frame}`
        const classified = await classifyClothingWithNvidia(
          NVIDIA_TOKEN,
          imageUrl,
          getVisionFallbackKeys,
          VISION_PRIMARY_PROVIDER,
        )
        frameResults.push({ frameIndex, ...classified })
      }
      return new Response(JSON.stringify({ success: true, frames: frameResults }), {
        status: 200, headers: { ...corsHeaders, 'Content-Type': 'application/json' },
      })
    }

    if (isMultiGarmentBatch) {
      const timestampsMs: number[] | undefined = body?.timestampsMs
      let totalCropCpuMs = 0
      let cropBudgetExceeded = false
      const frameResults = await mapWithConcurrency(frames as string[], 3, async (frame, frameIndex) => {
        const normalizedFrame = frame.startsWith('data:')
          ? frame.replace(/^data:image\/jpg;/i, 'data:image/jpeg;')
          : `data:image/jpeg;base64,${frame}`
        let detectedItems: DetectedMultiGarmentItem[]
        try {
          detectedItems = await detectMultipleGarmentsWithNvidia(
            NVIDIA_TOKEN,
            normalizedFrame,
            getVisionFallbackKeys,
            VISION_PRIMARY_PROVIDER,
          )
        } catch {
          return {
            frameIndex,
            ...(timestampsMs !== undefined ? { timestampMs: timestampsMs[frameIndex] } : {}),
            items: [],
            failed: true,
            error: 'frame_analysis_failed',
          }
        }
        const sortedItems = [...detectedItems].sort((a, b) => b.confidence - a.confidence)
        let decoded: DecodedImage | null = null
        let frameCropBudgetExceeded = false
        if (sortedItems.length > 0) {
          if (totalCropCpuMs >= MAX_BATCH_CROP_CPU_MS) {
            frameCropBudgetExceeded = true
            cropBudgetExceeded = true
          } else {
            const decodeStart = Date.now()
            try {
              decoded = decodeImageDataUrl(normalizedFrame, { maxPixels: MAX_POSTPROCESS_PIXELS })
            } catch (decodeError) {
              console.warn('Frame image decode failed, falling back to full frame:', decodeError)
            } finally {
              totalCropCpuMs += Date.now() - decodeStart
            }
          }
        }
        const items = sortedItems.map((item) => {
          let cropDataUrl = normalizedFrame
          let cropSkipped = frameCropBudgetExceeded
          if (!cropSkipped && decoded && decoded.width > 0 && decoded.height > 0) {
            if (totalCropCpuMs >= MAX_BATCH_CROP_CPU_MS) {
              cropSkipped = true
              cropBudgetExceeded = true
            } else {
              const cropStart = Date.now()
              try {
                cropDataUrl = cropDecodedImageToJpegDataUrl(decoded, item.bbox)
              } catch (cropError) {
                console.warn('Item crop encoding failed, falling back to full frame:', cropError)
              } finally {
                totalCropCpuMs += Date.now() - cropStart
              }
            }
          }
          return {
            ...item,
            cropDataUrl,
            ...(cropSkipped
              ? { cropSkipped: true, cropFallbackReason: 'cpu_budget_exceeded' as const }
              : {}),
          }
        })
        decoded = null
        return {
          frameIndex,
          ...(timestampsMs !== undefined ? { timestampMs: timestampsMs[frameIndex] } : {}),
          items,
        }
      })

      const failedFrames = frameResults.filter((f) => 'failed' in f && f.failed === true).length
      if (failedFrames === frameResults.length) {
        throw new ClassificationUnavailableError()
      }

      return new Response(
        JSON.stringify({
          success: true,
          partial: failedFrames > 0,
          failedFrames,
          ...(cropBudgetExceeded ? { cropBudgetExceeded: true } : {}),
          frames: frameResults,
        }),
        {
          status: 200,
          headers: { ...corsHeaders, 'Content-Type': 'application/json' },
        },
      )
    }

    const imageDataUrl = image.startsWith('data:') ? image : `data:image/jpeg;base64,${image}`

    const shouldClassify =
      operation === 'classify' ||
      operation === 'describe' ||
      operation === 'all' ||
      operation === 'studio_photo'
    const shouldNormalizeAngle = operation === 'remove_bg' || operation === 'all'
    // studio_photo only classifies; background removal is intentionally skipped.
    // The original photo is returned as-is so the user's image is preserved.
    const shouldRemoveBackground = operation === 'remove_bg' || operation === 'all'
    const shouldEnhanceClothing = operation === 'remove_bg' || operation === 'all'

    let result: any = {}
    let initialDetectedBox: DetectionBox | null = null
    let classificationImageDataUrl = imageDataUrl

    // studio_photo: no pre-detection crop needed — we only classify, not cut out.
    // Keeping the block intentionally empty so the full image reaches the classifier.

    // Classification and description through NVIDIA.
    if (shouldClassify) {
      const classificationResult = await classifyClothingWithNvidia(
        NVIDIA_TOKEN,
        classificationImageDataUrl,
        getVisionFallbackKeys,
        VISION_PRIMARY_PROVIDER,
      )

      result.classification = classificationResult.classification
      result.description = classificationResult.description
    }

    // Angle Normalization - Convert any angle to standard flat lay view
    let normalizedImageUrl: string | null = null
    
    if (shouldNormalizeAngle && REPLICATE_TOKEN) {
      console.log('Starting angle normalization...')
      try {
        const imageDataUrl = image.startsWith('data:') ? image : `data:image/jpeg;base64,${image}`
        
        // Use image-to-image model to normalize angle to flat lay
        const normalizeResponse = await fetch('https://api.replicate.com/v1/predictions', {
          method: 'POST',
          headers: {
            'Authorization': `Token ${REPLICATE_TOKEN}`,
            'Content-Type': 'application/json',
          },
          body: JSON.stringify({
            // SDXL img2img for viewpoint transformation
            version: '39ed52f2a78e934b3ba6e2a89ff5fe015787ab9b000a95e0e5d5ee92b3455a51',
            input: {
              image: imageDataUrl,
              prompt: 'clothing item in flat lay photography style, viewed directly from above, 90 degree top-down angle, garment laid flat on surface, straight overhead perspective, no perspective distortion, parallel to camera, e-commerce product photography',
              negative_prompt: 'hanging clothes, mannequin, model wearing, side view, angled view, perspective, 3d render, tilted, folded, crumpled, shadow on clothes',
              strength: 0.55,
              num_inference_steps: 30,
              guidance_scale: 8.0,
            },
          }),
        })

        const normalizePrediction = normalizeResponse.ok ? await normalizeResponse.json() : null

        // Poll for normalization result
        let normalizeStatus = normalizePrediction?.status
        let normalizeOutput = normalizePrediction?.output ?? null
        let normalizePolls = 0
        const MAX_NORMALIZE_POLLS = 50 // Allow up to 50 seconds

        if (normalizePrediction?.id && (normalizeStatus === 'starting' || normalizeStatus === 'processing')) {
          while (normalizeStatus !== 'succeeded' && normalizeStatus !== 'failed' && normalizeStatus !== 'canceled' && normalizePolls < MAX_NORMALIZE_POLLS) {
            await new Promise(r => setTimeout(r, 1000))
            const pollResponse = await fetch(`https://api.replicate.com/v1/predictions/${encodeURIComponent(normalizePrediction.id)}`, {
              headers: { 'Authorization': `Token ${REPLICATE_TOKEN}` },
            })
            if (!pollResponse.ok) {
              normalizeStatus = 'failed'
              break
            }
            const poll = await pollResponse.json()
            normalizeStatus = poll?.status
            normalizeOutput = poll?.output
            normalizePolls++
          }
        }

        if (normalizeStatus === 'succeeded' && normalizeOutput) {
          console.log('Angle normalization completed successfully')
          normalizedImageUrl = normalizeOutput
        } else {
          console.warn(`Angle normalization ${!normalizePrediction?.id ? 'creation failed' : normalizeStatus === 'failed' ? 'failed' : 'timed out'}, using original image`)
          normalizedImageUrl = imageDataUrl
        }
      } catch (normalizeError) {
        console.warn('Angle normalization error:', normalizeError)
        normalizedImageUrl = image.startsWith('data:') ? image : `data:image/jpeg;base64,${image}`
      }
    }

    // Background Removal - local studio cutout for AI Studio, Replicate rembg for legacy flows
    let processedImageUrl: string | null = null
    
    if (shouldRemoveBackground) {
      if (operation === 'studio_photo') {
        let detectedBox: DetectionBox | null = initialDetectedBox
        let overlayBoxes: DetectionBox[] = []
        let localCutoutError: string | null = null
        try {
          const refinedBox = await detectGarmentBoxWithNvidia(
            NVIDIA_TOKEN,
            imageDataUrl,
            result.classification?.category,
            result.classification?.section,
          )
          if (refinedBox) {
            detectedBox = refinedBox
          }
        } catch (groundingError) {
          console.warn('NVIDIA Grounding DINO refinement failed:', groundingError)
        }

        try {
          overlayBoxes = await detectOverlayBoxesWithNvidia(
            NVIDIA_TOKEN,
            imageDataUrl,
            detectedBox,
          )
          if (overlayBoxes.length > 0) {
            console.log('NVIDIA overlay detections:', overlayBoxes.map((box) => ({
              phrase: box.phrase,
              confidence: box.confidence,
              box: [box.x, box.y, box.width, box.height],
            })))
          }
        } catch (overlayError) {
          console.warn('NVIDIA overlay detection failed:', overlayError)
        }

        const localCutout = await createLocalStudioCutout(imageDataUrl, detectedBox, overlayBoxes)
        localCutoutError = localCutout.error
        if (localCutout.dataUrl) {
          result.cutoutUrl = localCutout.dataUrl
          processedImageUrl = localCutout.dataUrl
          console.log('✅ Local studio cutout succeeded')
        } else {
          console.warn('❌ Local studio cutout failed:', localCutoutError)
          // Fallback to original image as data URL so client has something to show
          result.cutoutUrl = imageDataUrl
          processedImageUrl = null // Signal that we need Replicate fallback
        }

        if (localCutoutError) {
          result.localCutoutError = localCutoutError
        }
      }

      // If local cutout failed and we have Replicate token, try Replicate fallback
      if (!processedImageUrl && REPLICATE_TOKEN) {
        console.log('🔄 Falling back to Replicate for background removal...')
        // Use normalized image if available, otherwise use original
        const imageToProcess = normalizedImageUrl || (image.startsWith('data:') ? image : `data:image/jpeg;base64,${image}`)
        
        const replicateResponse = await fetch('https://api.replicate.com/v1/predictions', {
          method: 'POST',
          headers: {
            'Authorization': `Token ${REPLICATE_TOKEN}`,
            'Content-Type': 'application/json',
          },
          body: JSON.stringify({
            version: 'fb8af171cfa1616ddcf1242c093f9c46bcada5ad4cf6f2fbe8b81b330ec5c003',
            input: { image: imageToProcess },
          }),
        })
        
        const prediction = replicateResponse.ok ? await replicateResponse.json() : null
        
        let status = prediction?.status
        let output = prediction?.output ?? null
        let polls = 0
        const MAX_POLLS = 30
        
        if (prediction?.id && (status === 'starting' || status === 'processing')) {
          while (status !== 'succeeded' && status !== 'failed' && status !== 'canceled' && polls < MAX_POLLS) {
            await new Promise(r => setTimeout(r, 1000))
            const pollResponse = await fetch(`https://api.replicate.com/v1/predictions/${encodeURIComponent(prediction.id)}`, {
              headers: { 'Authorization': `Token ${REPLICATE_TOKEN}` },
            })
            if (!pollResponse.ok) {
              status = 'failed'
              break
            }
            const poll = await pollResponse.json()
            status = poll?.status
            output = poll?.output
            polls++
          }
        }
        
        if (!prediction?.id || status === 'failed' || status === 'canceled' || polls >= MAX_POLLS) {
          console.warn(`Replicate bg removal ${!prediction?.id ? 'creation failed' : status === 'failed' ? 'failed' : 'timed out'} after ${polls}s`)
        }
        
        result.cutoutUrl = output
        result.normalizedUrl = normalizedImageUrl // Return the normalized angle image
        processedImageUrl = output
      }
    }

    // Clothing Enhancement - "Iron" the clothes (smooth, flatten, professional look)
    if (shouldEnhanceClothing && processedImageUrl && REPLICATE_TOKEN) {
      console.log('Starting clothing enhancement (ironing)...')
      try {
        // Use image-to-image model to smooth/iron the clothing
        const enhanceResponse = await fetch('https://api.replicate.com/v1/predictions', {
          method: 'POST',
          headers: {
            'Authorization': `Token ${REPLICATE_TOKEN}`,
            'Content-Type': 'application/json',
          },
          body: JSON.stringify({
            // Using SDXL for image-to-image enhancement
            version: '39ed52f2a78e934b3ba6e2a89ff5fe015787ab9b000a95e0e5d5ee92b3455a51',
            input: {
              image: processedImageUrl,
              prompt: 'professional flat lay clothing product photo, perfectly ironed garment, smooth fabric, no wrinkles, clean edges, white background, studio lighting, high quality e-commerce photography, crisp and clean',
              negative_prompt: 'wrinkled, creased, folded, messy, shadow, dark, low quality, blurry, distorted',
              strength: 0.35,
              num_inference_steps: 25,
              guidance_scale: 7.5,
            },
          }),
        })

        const enhancePrediction = enhanceResponse.ok ? await enhanceResponse.json() : null

        // Poll for enhancement result
        let enhanceStatus = enhancePrediction?.status
        let enhanceOutput = enhancePrediction?.output ?? null
        let enhancePolls = 0
        const MAX_ENHANCE_POLLS = 45 // Allow up to 45 seconds for enhancement

        if (enhancePrediction?.id && (enhanceStatus === 'starting' || enhanceStatus === 'processing')) {
          while (enhanceStatus !== 'succeeded' && enhanceStatus !== 'failed' && enhanceStatus !== 'canceled' && enhancePolls < MAX_ENHANCE_POLLS) {
            await new Promise(r => setTimeout(r, 1000))
            const pollResponse = await fetch(`https://api.replicate.com/v1/predictions/${encodeURIComponent(enhancePrediction.id)}`, {
              headers: { 'Authorization': `Token ${REPLICATE_TOKEN}` },
            })
            if (!pollResponse.ok) {
              enhanceStatus = 'failed'
              break
            }
            const poll = await pollResponse.json()
            enhanceStatus = poll?.status
            enhanceOutput = poll?.output
            enhancePolls++
          }
        }

        if (enhanceStatus === 'succeeded' && enhanceOutput) {
          console.log('Clothing enhancement (ironing) completed successfully')
          result.enhancedUrl = enhanceOutput
          // Use enhanced image as the final cutout
          result.cutoutUrl = enhanceOutput
        } else {
          console.warn(`Clothing enhancement ${!enhancePrediction?.id ? 'creation failed' : enhanceStatus === 'failed' ? 'failed' : 'timed out'}, using original cutout`)
        }
      } catch (enhanceError) {
        console.warn('Clothing enhancement error:', enhanceError)
        // Continue with original cutout if enhancement fails
      }
    }

    // For studio_photo the original image IS the intended result (no bg removal).
    // For all other operations fall back to the original if nothing was produced.
    if (!result.cutoutUrl) {
      if (operation === 'studio_photo') {
        console.log('ℹ️ studio_photo: returning original image (no bg removal)')
      } else {
        console.warn('⚠️ cutoutUrl not set, falling back to original image')
      }
      result.cutoutUrl = imageDataUrl
    }

    console.log('✅ AI processing complete:', {
      operation,
      hasCutoutUrl: !!result.cutoutUrl,
      hasClassification: !!result.classification,
      hasEnhancedUrl: !!result.enhancedUrl,
    })

    return new Response(
      JSON.stringify({ success: true, ...result }),
      { headers: { ...corsHeaders, 'Content-Type': 'application/json' } }
    )

  } catch (error) {
    if (error instanceof ClassificationUnavailableError) {
      return new Response(JSON.stringify({ success: false, classification: null, error: 'ai_classification_unavailable' }), {
        status: 503, headers: { ...corsHeaders, 'Content-Type': 'application/json' },
      })
    }
    // FIX 5: TypeScript safe error handling (error is 'unknown' type)
    const message = error instanceof Error ? error.message : 'Internal server error'
    return new Response(
      JSON.stringify({ error: message }),
      { status: 500, headers: { ...corsHeaders, 'Content-Type': 'application/json' } }
    )
  }
})
