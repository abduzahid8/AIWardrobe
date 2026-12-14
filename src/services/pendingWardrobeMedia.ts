import * as FileSystem from 'expo-file-system/legacy';
import { decode, encode } from 'base64-arraybuffer';
import { authEvents } from '../../store/authEvents';
import { readWardrobeImageInput, wardrobeMediaReference, WardrobeMediaError, WARDROBE_MEDIA_MAX_BYTES } from './wardrobeMedia';

const ROOT = 'aiwardrobe-pending-media';
const UUID = '[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}';
const validId = new RegExp(`^${UUID}$`, 'i');
const managedPath = new RegExp(`/${ROOT}/(${UUID})/(${UUID})\\.(jpg|png|webp|heic|heif)$`, 'i');
const HEADER_PROBE_BYTES = 16;
const MIME_EXTENSIONS: Record<string, string> = {
  'image/jpeg': 'jpg',
  'image/png': 'png',
  'image/webp': 'webp',
  'image/heic': 'heic',
  'image/heif': 'heif',
};

function matchesMagicBytes(buffer: ArrayBuffer, mime: string): boolean {
  const bytes = new Uint8Array(buffer);
  const ascii = (start: number, end: number) =>
    bytes.length >= end ? String.fromCharCode(...bytes.slice(start, end)) : '';
  if (mime === 'image/jpeg') return bytes.length >= 3 && bytes[0] === 255 && bytes[1] === 216 && bytes[2] === 255;
  if (mime === 'image/png') return bytes.length >= 8 && [137, 80, 78, 71, 13, 10, 26, 10].every((byte, idx) => bytes[idx] === byte);
  if (mime === 'image/webp') return bytes.length >= 12 && ascii(0, 4) === 'RIFF' && ascii(8, 12) === 'WEBP';
  if (mime === 'image/heic' || mime === 'image/heif') {
    return bytes.length >= 12 && ascii(4, 8) === 'ftyp' && ['heic', 'heix', 'hevc', 'hevx', 'mif1', 'msf1', 'heif'].includes(ascii(8, 12));
  }
  return false;
}

function detectMimeFromHeader(buffer: ArrayBuffer): string | null {
  for (const mime of Object.keys(MIME_EXTENSIONS)) {
    if (matchesMagicBytes(buffer, mime)) return mime;
  }
  return null;
}

let fileWork: Promise<void> = Promise.resolve();
function serialize<T>(action: () => Promise<T>): Promise<T> {
  const operation = fileWork.then(action);
  fileWork = operation.then(() => undefined, () => undefined);
  return operation;
}
function stripPrivateVar(pathname: string): string {
  return pathname.startsWith('/private/var/') ? pathname.slice('/private'.length) : pathname;
}

export function pendingWardrobeImageReference(uri: string) {
  if (!uri.startsWith('file:') || uri.includes('\\')) return null;
  try {
    const parsed = new URL(uri);
    if (parsed.search || parsed.hash) return null;
    const rawSegments = parsed.pathname.split('/');
    if (rawSegments.length < 4 || rawSegments[rawSegments.length - 3] !== ROOT) return null;
    const decoded = rawSegments.map(segment => decodeURIComponent(segment));
    if (decoded.some(segment => segment === '..' || segment.includes('\0'))) return null;
    const normalizedPath = stripPrivateVar(decoded.join('/'));
    const match = normalizedPath.match(managedPath);
    return match ? { owner: match[1], id: match[2], extension: match[3] } : null;
  } catch { return null; }
}
function ownerDirectory(owner: string) {
  if (!validId.test(owner) || !FileSystem.documentDirectory) throw new WardrobeMediaError('invalid_source');
  return `${FileSystem.documentDirectory}${ROOT}/${owner}/`;
}

/** Rebase managed files after iOS changes the application's container path. */
export function resolvePendingWardrobeImage(uri: string, owner: string): string | undefined {
  const stored = pendingWardrobeImageReference(uri);
  if (!stored) return uri;
  if (stored.owner !== owner || !FileSystem.documentDirectory) return undefined;
  return `${ownerDirectory(owner)}${stored.id}.${stored.extension}`;
}

/** Native-only: commit validated original bytes in Documents before queue persistence. */
export async function stageNativeWardrobeImage(owner: string, imageId: string, uri: string, mimeType?: string | null): Promise<string> {
  const revision = authEvents.getRevision();
  const check = () => {
    if (revision !== authEvents.getRevision() || !authEvents.canApplyToUser(owner)) throw new WardrobeMediaError('account_changed');
  };
  check();
  if (!validId.test(owner) || !validId.test(imageId)) throw new WardrobeMediaError('invalid_source');
  const cloud = wardrobeMediaReference(uri);
  if (cloud) {
    if (cloud.owner !== owner) throw new WardrobeMediaError('access_denied');
    return cloud.canonicalUrl;
  }
  if (/^https?:\/\//i.test(uri)) return uri;
  // Queue the read as well as the commit: native fetch and base64 encoding
  // otherwise allocate complete copies for every concurrently submitted photo.
  return serialize(async () => {
    check();
    const source = resolvePendingWardrobeImage(uri, owner);
    if (!source) throw new WardrobeMediaError('access_denied');
    const directory = ownerDirectory(owner);
    if (/^file:/i.test(source)) {
      // Reject missing, directory, or oversized files before reading or copying bytes.
      const info = await FileSystem.getInfoAsync(source);
      check();
      if (!info.exists || info.isDirectory) throw new WardrobeMediaError('invalid_source');
      if (!Number.isSafeInteger(info.size) || info.size <= 0 || info.size > WARDROBE_MEDIA_MAX_BYTES) {
        throw new WardrobeMediaError('invalid_size');
      }

      if (typeof FileSystem.copyAsync === 'function') {
        const suffix = source.split(/[?#]/)[0].split('.').pop()?.toLowerCase();
        const normalizedSuffix = suffix === 'jpeg' ? 'jpg' : suffix;
        const explicitExtMime = Object.entries(MIME_EXTENSIONS).find(([, ext]) => ext === normalizedSuffix)?.[0];
        const declaredType = (mimeType || explicitExtMime || '').toLowerCase().replace('image/jpg', 'image/jpeg');
        if (declaredType && !MIME_EXTENSIONS[declaredType]) {
          throw new WardrobeMediaError('unsupported_format');
        }

        const headerEncoded = (
          await FileSystem.readAsStringAsync(source, {
            encoding: FileSystem.EncodingType.Base64,
            position: 0,
            length: Math.min(info.size, HEADER_PROBE_BYTES),
          })
        ).replace(/\s/g, '');
        check();
        if (!headerEncoded) throw new WardrobeMediaError('invalid_source');
        const headerBytes = decode(headerEncoded);
        const resolvedType = declaredType || detectMimeFromHeader(headerBytes) || 'image/jpeg';
        if (!MIME_EXTENSIONS[resolvedType]) throw new WardrobeMediaError('unsupported_format');
        if (!matchesMagicBytes(headerBytes, resolvedType)) {
          throw new WardrobeMediaError('invalid_source');
        }

        const extension = MIME_EXTENSIONS[resolvedType];
        const destination = `${directory}${imageId}.${extension}`;
        const temporary = `${directory}.${imageId}.${extension}.pending`;
        check();
        await FileSystem.makeDirectoryAsync(directory, { intermediates: true });
        check();
        const existing = await FileSystem.getInfoAsync(destination);
        check();
        if (existing.exists) {
          if (existing.isDirectory || existing.size !== info.size) {
            throw new WardrobeMediaError('invalid_source');
          }
          if (source !== destination) {
            const [saved, candidate] = await Promise.all([
              FileSystem.readAsStringAsync(destination, { encoding: FileSystem.EncodingType.Base64 }),
              FileSystem.readAsStringAsync(source, { encoding: FileSystem.EncodingType.Base64 }),
            ]);
            check();
            if (saved.replace(/\s/g, '') !== candidate.replace(/\s/g, '')) {
              throw new WardrobeMediaError('invalid_source');
            }
          }
          return destination;
        }

        let moved = false;
        try {
          await FileSystem.copyAsync({ from: source, to: temporary });
          check();
          const copied = await FileSystem.getInfoAsync(temporary);
          check();
          if (!copied.exists || copied.isDirectory || copied.size !== info.size) {
            throw new WardrobeMediaError('invalid_source');
          }
          await FileSystem.moveAsync({ from: temporary, to: destination });
          moved = true;
          check();
          const committed = await FileSystem.getInfoAsync(destination);
          check();
          if (!committed.exists || committed.isDirectory || committed.size !== info.size) {
            throw new WardrobeMediaError('invalid_source');
          }
          return destination;
        } catch (error) {
          await FileSystem.deleteAsync(temporary, { idempotent: true }).catch(() => undefined);
          if (moved) await FileSystem.deleteAsync(destination, { idempotent: true }).catch(() => undefined);
          throw error;
        }
      }
    }
    const { bytes, extension } = await readWardrobeImageInput(source, mimeType, check);
    const encoded = encode(bytes);
    const destination = `${directory}${imageId}.${extension}`;
    const temporary = `${directory}.${imageId}.${extension}.pending`;
    check();
    await FileSystem.makeDirectoryAsync(directory, { intermediates: true });
    check();
    const existing = await FileSystem.getInfoAsync(destination);
    if (existing.exists) {
      if (existing.isDirectory) throw new WardrobeMediaError('invalid_source');
      const saved = await FileSystem.readAsStringAsync(destination, { encoding: FileSystem.EncodingType.Base64 });
      check();
      if (saved !== encoded) throw new WardrobeMediaError('invalid_source');
      return destination; // Idempotent retry cannot silently replace another photo.
    }
    let moved = false;
    try {
      await FileSystem.writeAsStringAsync(temporary, encoded, { encoding: FileSystem.EncodingType.Base64 });
      check();
      await FileSystem.moveAsync({ from: temporary, to: destination }); moved = true;
      check();
      const committed = await FileSystem.getInfoAsync(destination);
      check();
      if (!committed.exists || committed.isDirectory || committed.size !== bytes.byteLength) throw new WardrobeMediaError('invalid_source');
      return destination;
    } catch (error) {
      await FileSystem.deleteAsync(temporary, { idempotent: true }).catch(() => undefined);
      if (moved) await FileSystem.deleteAsync(destination, { idempotent: true }).catch(() => undefined);
      throw error;
    }
  });
}

/** Delete only managed files belonging to the explicitly supplied former owner. */
export function removePendingWardrobeImage(owner: string, uri: string): Promise<void> {
  const stored = pendingWardrobeImageReference(uri);
  if (!stored || stored.owner !== owner) return Promise.resolve();
  const path = resolvePendingWardrobeImage(uri, owner);
  return path ? serialize(() => FileSystem.deleteAsync(path, { idempotent: true })) : Promise.resolve();
}
export function clearPendingWardrobeImages(owner: string): Promise<void> {
  const directory = ownerDirectory(owner);
  return serialize(() => FileSystem.deleteAsync(directory, { idempotent: true }));
}
/** Account-boundary cleanup also removes orphaned files without persisted rows.
 * Share the staging queue so a previously started commit cannot recreate files
 * after deletion. A superseded cleanup cannot delete a newer account's files.
 */
export function clearAllPendingWardrobeImages(expectedRevision: number): Promise<void> {
  return serialize(async () => {
    const check = () => {
      if (expectedRevision !== authEvents.getRevision()) throw new WardrobeMediaError('account_changed');
    };
    check();
    if (!FileSystem.documentDirectory) throw new WardrobeMediaError('invalid_source');
    await FileSystem.deleteAsync(`${FileSystem.documentDirectory}${ROOT}/`, { idempotent: true });
    check();
  });
}
export const flushPendingWardrobeImageWork = () => fileWork;
