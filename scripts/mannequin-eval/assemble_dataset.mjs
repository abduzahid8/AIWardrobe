#!/usr/bin/env node
/**
 * Real-World Test Dataset Assembler & Fail-Closed Verifier (R4)
 *
 * Downloads/verifies pinned real-person photos and real multi-garment outfits
 * (bundled studio cutouts + live catalog product shots) into the gitignored
 * `scripts/mannequin-eval/dataset/` directory and writes `dataset/manifest.json`.
 *
 * Fail-closed guarantees:
 * - Exits with code 1 if fewer than 10 distinct real-person photos are verified.
 * - Exits with code 1 if any photo matches a disallowed synthetic mannequin/fixture
 *   or fails sharp image/resolution/variance verification.
 * - Exits with code 1 if fewer than 6 multi-garment outfits or 15 test cases validate.
 *
 * Usage:
 *   node scripts/mannequin-eval/assemble_dataset.mjs
 *   MANNEQUIN_EVAL_PHOTO_DIR=/path/to/local/people node scripts/mannequin-eval/assemble_dataset.mjs
 */

import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import sharp from 'sharp';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..', '..');

const USER_AGENT = 'AIWardrobe-MannequinEval/1.0 (https://github.com/aiwardrobe)';
const ALLOWED_FORMATS = new Set(['jpeg', 'png', 'webp']);
const DISALLOWED_NAME_RE = /(mannequin_front|mannequin_side|blank_mannequin|synthetic_figure|placeholder)/i;

function parseArgs(argv) {
  const args = {
    sourcesPath: path.join(__dirname, 'sources.json'),
    datasetDir: path.join(__dirname, 'dataset'),
    photoDirOverride: process.env.MANNEQUIN_EVAL_PHOTO_DIR ? path.resolve(process.env.MANNEQUIN_EVAL_PHOTO_DIR) : null,
  };
  for (let i = 0; i < argv.length; i += 1) {
    if (argv[i] === '--sources' && argv[i + 1]) {
      args.sourcesPath = path.resolve(argv[++i]);
    } else if (argv[i] === '--out-dir' && argv[i + 1]) {
      args.datasetDir = path.resolve(argv[++i]);
    } else if (argv[i] === '--photo-dir' && argv[i + 1]) {
      args.photoDirOverride = path.resolve(argv[++i]);
    }
  }
  return args;
}

function sha256Hex(buffer) {
  return crypto.createHash('sha256').update(buffer).digest('hex');
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function fetchBuffer(url, fallbackUrl) {
  const candidates = [url, fallbackUrl].filter(Boolean);
  let lastErr = null;
  for (const candidate of candidates) {
    for (let attempt = 1; attempt <= 3; attempt += 1) {
      try {
        const res = await fetch(candidate, {
          headers: { 'User-Agent': USER_AGENT, Accept: 'image/*,*/*;q=0.8' },
          signal: AbortSignal.timeout(20000),
        });
        if (!res.ok) {
          lastErr = new Error(`HTTP ${res.status} fetching ${candidate}`);
          if (res.status === 429 || res.status >= 500) {
            await sleep(attempt * 800);
            continue;
          }
          break;
        }
        const buf = Buffer.from(await res.arrayBuffer());
        if (buf.length === 0) {
          lastErr = new Error(`Empty response body from ${candidate}`);
          break;
        }
        return { buffer: buf, resolvedUrl: res.url || candidate };
      } catch (err) {
        lastErr = err;
        await sleep(attempt * 500);
      }
    }
  }
  throw lastErr || new Error(`Failed to download ${url}`);
}

async function verifyImageBuffer(buffer, label, minEdgePx, disallowedHashes, minStdev = 8) {
  const hash = sha256Hex(buffer);
  if (disallowedHashes.has(hash)) {
    throw new Error(`${label}: matches disallowed synthetic fixture sha256=${hash}`);
  }
  const image = sharp(buffer, { limitInputPixels: 32_000_000 });
  const meta = await image.metadata();
  if (!meta.format || !ALLOWED_FORMATS.has(meta.format)) {
    throw new Error(`${label}: unsupported image format "${meta.format}"`);
  }
  if (!meta.width || !meta.height) {
    throw new Error(`${label}: missing image dimensions`);
  }
  if (Math.min(meta.width, meta.height) < minEdgePx) {
    throw new Error(`${label}: image ${meta.width}x${meta.height} below minimum edge ${minEdgePx}px`);
  }
  const stats = await image.stats();
  const maxStdev = Math.max(...stats.channels.slice(0, 3).map((c) => c.stdev || 0));
  const alphaStdev = meta.hasAlpha && stats.channels[3] ? stats.channels[3].stdev || 0 : 0;
  if (Math.max(maxStdev, alphaStdev) < minStdev) {
    throw new Error(`${label}: image appears blank or flat (max RGB stdev=${maxStdev.toFixed(2)})`);
  }
  return {
    sha256: hash,
    width: meta.width,
    height: meta.height,
    format: meta.format,
    hasAlpha: Boolean(meta.hasAlpha),
    bytes: buffer.length,
  };
}

function findOverridePhoto(photoDir, person) {
  const candidates = [
    person.filename,
    `${person.id}.jpg`,
    `${person.id}.jpeg`,
    `${person.id}.png`,
    `${person.id}.webp`,
  ].filter(Boolean);
  for (const name of candidates) {
    const p = path.join(photoDir, name);
    if (fs.existsSync(p) && fs.statSync(p).isFile()) {
      return p;
    }
  }
  return null;
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  if (!fs.existsSync(args.sourcesPath)) {
    throw new Error(`Sources manifest not found: ${args.sourcesPath}`);
  }

  const sources = JSON.parse(fs.readFileSync(args.sourcesPath, 'utf8'));
  const reqs = sources.requirements || {};
  const minPeople = Number(reqs.minPeople ?? 10);
  const minOutfits = Number(reqs.minOutfits ?? 6);
  const minTestCases = Number(reqs.minTestCases ?? 15);
  const minEdgePx = Number(reqs.minImageEdgePx ?? 320);

  const disallowedHashes = new Set(
    (sources.disallowedSyntheticFixtures || []).map((f) => String(f.sha256 || '').toLowerCase()).filter(Boolean)
  );
  // Also compute live hashes of repo synthetic fixtures if present on disk
  for (const rel of ['assets/images/mannequin_front.jpg', 'assets/images/mannequin_side.jpg', 'backend/api/blank_mannequin.jpg']) {
    const abs = path.join(REPO_ROOT, rel);
    if (fs.existsSync(abs)) {
      disallowedHashes.add(sha256Hex(fs.readFileSync(abs)));
    }
  }

  const peopleDir = path.join(args.datasetDir, 'people');
  const garmentsDir = path.join(args.datasetDir, 'garments');
  fs.mkdirSync(peopleDir, { recursive: true });
  fs.mkdirSync(garmentsDir, { recursive: true });

  const errors = [];
  const verifiedPeople = [];
  const seenPersonHashes = new Set();

  console.log(`[assemble_dataset] Verifying ${(sources.people || []).length} real-person subjects...`);
  for (const person of sources.people || []) {
    try {
      if (DISALLOWED_NAME_RE.test(person.filename || '') || DISALLOWED_NAME_RE.test(person.id || '')) {
        throw new Error(`Disallowed synthetic person fixture name: ${person.id}`);
      }
      const destPath = path.join(peopleDir, person.filename);
      let buf = null;
      let origin = person.url;

      if (args.photoDirOverride) {
        const overridePath = findOverridePhoto(args.photoDirOverride, person);
        if (!overridePath) {
          throw new Error(`Missing photo for ${person.id} in MANNEQUIN_EVAL_PHOTO_DIR=${args.photoDirOverride}`);
        }
        if (DISALLOWED_NAME_RE.test(path.basename(overridePath))) {
          throw new Error(`Disallowed synthetic file in MANNEQUIN_EVAL_PHOTO_DIR: ${overridePath}`);
        }
        buf = fs.readFileSync(overridePath);
        origin = overridePath;
      } else {
        if (fs.existsSync(destPath)) {
          const existing = fs.readFileSync(destPath);
          if (!person.sha256 || sha256Hex(existing) === person.sha256) {
            buf = existing;
          }
        }
        if (!buf) {
          const fetched = await fetchBuffer(person.url, person.fallbackUrl);
          buf = fetched.buffer;
          await sleep(250);
        }
      }

      const info = await verifyImageBuffer(buf, person.id, minEdgePx, disallowedHashes);
      if (!args.photoDirOverride && person.sha256 && info.sha256 !== person.sha256) {
        throw new Error(`${person.id}: sha256 mismatch (expected ${person.sha256}, got ${info.sha256})`);
      }
      if (seenPersonHashes.has(info.sha256)) {
        throw new Error(`${person.id}: duplicate photo sha256=${info.sha256} (must be distinct real people)`);
      }
      seenPersonHashes.add(info.sha256);

      fs.writeFileSync(destPath, buf);
      verifiedPeople.push({
        id: person.id,
        filename: person.filename,
        localPath: path.relative(REPO_ROOT, destPath),
        sourceUrl: origin,
        commonsPageUrl: person.commonsPageUrl || null,
        license: person.license,
        attribution: person.attribution,
        sha256: info.sha256,
        width: info.width,
        height: info.height,
        format: info.format,
        bytes: info.bytes,
        expectedBodyType: person.expectedBodyType,
        expectedFraming: person.expectedFraming,
        expectedPoseType: person.expectedPoseType,
        expectedGenderPresentation: person.expectedGenderPresentation,
        shoulderToHipBucket: person.shoulderToHipBucket,
        lightingAndBackground: person.lightingAndBackground,
      });
      console.log(`  [OK] ${person.id}: ${info.width}x${info.height} ${info.format} (${person.expectedBodyType}, ${person.expectedPoseType}, ${person.expectedFraming})`);
    } catch (err) {
      errors.push(`Person ${person.id}: ${err.message}`);
      console.error(`  [FAIL] ${person.id}: ${err.message}`);
    }
  }

  if (verifiedPeople.length < minPeople) {
    throw new Error(
      `Fail-closed: verified only ${verifiedPeople.length} distinct real-person photos (minimum required: ${minPeople}). Errors: ${errors.join(' | ')}`
    );
  }

  console.log(`[assemble_dataset] Verifying ${(sources.garments || []).length} garments...`);
  const verifiedGarments = [];
  const garmentById = new Map();

  for (const garment of sources.garments || []) {
    try {
      let buf = null;
      let destFilename = null;
      let sourceRef = null;

      if (garment.sourceType === 'bundled') {
        const repoFile = path.join(REPO_ROOT, garment.repoPath);
        if (!fs.existsSync(repoFile)) {
          throw new Error(`Missing bundled garment file: ${garment.repoPath}`);
        }
        buf = fs.readFileSync(repoFile);
        destFilename = `${garment.id}${path.extname(garment.repoPath) || '.png'}`;
        sourceRef = garment.repoPath;
      } else if (garment.sourceType === 'catalog') {
        destFilename = `${garment.id}.jpg`;
        const cachedPath = path.join(garmentsDir, destFilename);
        if (fs.existsSync(cachedPath)) {
          const existing = fs.readFileSync(cachedPath);
          if (!garment.sha256 || sha256Hex(existing) === garment.sha256) {
            buf = existing;
          }
        }
        if (!buf) {
          const fetched = await fetchBuffer(garment.imageUrl, null);
          buf = fetched.buffer;
        }
        sourceRef = garment.imageUrl;
      } else {
        throw new Error(`Unsupported garment sourceType: ${garment.sourceType}`);
      }

      const info = await verifyImageBuffer(buf, garment.id, minEdgePx, disallowedHashes, 4);
      if (garment.sha256 && info.sha256 !== garment.sha256) {
        throw new Error(`${garment.id}: sha256 mismatch (expected ${garment.sha256}, got ${info.sha256})`);
      }

      const destPath = path.join(garmentsDir, destFilename);
      fs.writeFileSync(destPath, buf);

      const entry = {
        id: garment.id,
        name: garment.name,
        brand: garment.brand,
        slot: garment.slot,
        category: garment.category,
        subCategory: garment.subCategory,
        fitIntent: garment.fitIntent || 'regular',
        tuckPolicy: garment.tuckPolicy || 'auto',
        sourceType: garment.sourceType,
        sourceCatalog: garment.sourceCatalog || null,
        catalogId: garment.catalogId || null,
        sourceRef,
        localPath: path.relative(REPO_ROOT, destPath),
        sha256: info.sha256,
        width: info.width,
        height: info.height,
        format: info.format,
        hasAlpha: info.hasAlpha,
        bytes: info.bytes,
      };
      verifiedGarments.push(entry);
      garmentById.set(entry.id, entry);
      console.log(`  [OK] ${garment.id} (${garment.slot}, ${garment.sourceType}): ${info.width}x${info.height} ${info.format}`);
    } catch (err) {
      errors.push(`Garment ${garment.id}: ${err.message}`);
      console.error(`  [FAIL] ${garment.id}: ${err.message}`);
    }
  }

  const verifiedOutfits = [];
  const outfitById = new Map();
  for (const outfit of sources.outfits || []) {
    const resolvedGarments = (outfit.garmentIds || []).map((gid) => garmentById.get(gid)).filter(Boolean);
    if (resolvedGarments.length !== (outfit.garmentIds || []).length || resolvedGarments.length < 2) {
      errors.push(`Outfit ${outfit.id}: missing or insufficient garments (${resolvedGarments.length}/${(outfit.garmentIds || []).length})`);
      continue;
    }
    const entry = {
      id: outfit.id,
      name: outfit.name,
      style: outfit.style,
      garmentIds: outfit.garmentIds,
      slots: resolvedGarments.map((g) => g.slot),
      hasOuterwear: resolvedGarments.some((g) => g.slot === 'layer'),
    };
    verifiedOutfits.push(entry);
    outfitById.set(entry.id, entry);
  }

  if (verifiedOutfits.length < minOutfits) {
    throw new Error(`Fail-closed: verified only ${verifiedOutfits.length} multi-garment outfits (minimum required: ${minOutfits}).`);
  }

  const personById = new Map(verifiedPeople.map((p) => [p.id, p]));
  const verifiedTestCases = [];
  for (const tc of sources.testCases || []) {
    const person = personById.get(tc.personId);
    const outfit = outfitById.get(tc.outfitId);
    if (!person || !outfit) {
      errors.push(`TestCase ${tc.id}: unresolved personId="${tc.personId}" or outfitId="${tc.outfitId}"`);
      continue;
    }
    verifiedTestCases.push({
      id: tc.id,
      personId: person.id,
      outfitId: outfit.id,
      personPath: person.localPath,
      expectedBodyType: person.expectedBodyType,
      expectedFraming: person.expectedFraming,
      expectedPoseType: person.expectedPoseType,
      expectedGenderPresentation: person.expectedGenderPresentation,
      shoulderToHipBucket: person.shoulderToHipBucket,
      garments: outfit.garmentIds.map((gid) => {
        const g = garmentById.get(gid);
        return {
          id: g.id,
          name: g.name,
          slot: g.slot,
          category: g.category,
          subCategory: g.subCategory,
          fitIntent: g.fitIntent,
          tuckPolicy: g.tuckPolicy,
          imageUri: g.localPath,
          sourceRef: g.sourceRef,
        };
      }),
      notes: tc.notes || '',
    });
  }

  if (verifiedTestCases.length < minTestCases) {
    throw new Error(`Fail-closed: verified only ${verifiedTestCases.length} test cases (minimum required: ${minTestCases}).`);
  }

  // Validate and resolve special comparison & progression sheets
  const resolveGarmentRef = (gid) => {
    const g = garmentById.get(gid);
    if (!g) return null;
    return {
      id: g.id,
      name: g.name,
      slot: g.slot,
      category: g.category,
      subCategory: g.subCategory,
      fitIntent: g.fitIntent,
      tuckPolicy: g.tuckPolicy,
      imageUri: g.localPath,
      sourceRef: g.sourceRef,
    };
  };

  const specialSheets = {};
  if (sources.specialSheets?.crossBodyComparison) {
    const cfg = sources.specialSheets.crossBodyComparison;
    const cbPeople = [];
    for (const pid of cfg.personIds || []) {
      const p = personById.get(pid);
      if (!p) errors.push(`specialSheets.crossBodyComparison: unresolved personId="${pid}"`);
      else cbPeople.push(p);
    }
    const cbOutfits = [];
    for (const oid of cfg.outfitIds || []) {
      const o = outfitById.get(oid);
      if (!o) errors.push(`specialSheets.crossBodyComparison: unresolved outfitId="${oid}"`);
      else {
        cbOutfits.push({
          ...o,
          garments: o.garmentIds.map(resolveGarmentRef).filter(Boolean),
        });
      }
    }
    specialSheets.crossBodyComparison = {
      people: cbPeople,
      outfits: cbOutfits,
    };
  }

  if (sources.specialSheets?.layeringProgression) {
    const tracks = [];
    for (const track of sources.specialSheets.layeringProgression.tracks || []) {
      const p = personById.get(track.personId);
      if (!p) {
        errors.push(`specialSheets.layeringProgression.${track.id}: unresolved personId="${track.personId}"`);
        continue;
      }
      const stages = [];
      for (const stage of track.stages || []) {
        const resolved = (stage.garmentIds || []).map(resolveGarmentRef);
        if (resolved.some((g) => !g)) {
          errors.push(
            `specialSheets.layeringProgression.${track.id} stage "${stage.label}": unresolved garment in [${(stage.garmentIds || []).join(', ')}]`
          );
          continue;
        }
        stages.push({
          label: stage.label,
          garmentIds: stage.garmentIds || [],
          garments: resolved,
        });
      }
      tracks.push({
        id: track.id,
        label: track.label,
        person: p,
        stages,
      });
    }
    specialSheets.layeringProgression = { tracks };
  }

  if (errors.length > 0) {
    throw new Error(`Fail-closed: ${errors.length} validation error(s) encountered:\n- ${errors.join('\n- ')}`);
  }

  const countBy = (arr, key) =>
    arr.reduce((acc, item) => {
      const k = item[key] || 'unknown';
      acc[k] = (acc[k] || 0) + 1;
      return acc;
    }, {});

  const noOuterwearOutfitsCount = verifiedOutfits.filter((o) => !o.hasOuterwear).length;
  const noOuterwearTestCasesCount = verifiedTestCases.filter(
    (tc) => !tc.garments.some((g) => g.slot === 'layer')
  ).length;

  const manifest = {
    schemaVersion: 'mannequin-eval-dataset/v1',
    generatedAt: new Date().toISOString(),
    sourcesSchemaVersion: sources.schemaVersion,
    datasetDir: path.relative(REPO_ROOT, args.datasetDir),
    summary: {
      peopleCount: verifiedPeople.length,
      bodyTypeCounts: countBy(verifiedPeople, 'expectedBodyType'),
      poseCounts: countBy(verifiedPeople, 'expectedPoseType'),
      framingCounts: countBy(verifiedPeople, 'expectedFraming'),
      shoulderToHipBucketCounts: countBy(verifiedPeople, 'shoulderToHipBucket'),
      garmentsCount: verifiedGarments.length,
      garmentSourceCounts: countBy(verifiedGarments, 'sourceType'),
      garmentSlotCounts: countBy(verifiedGarments, 'slot'),
      outfitsCount: verifiedOutfits.length,
      noOuterwearOutfitsCount,
      testCasesCount: verifiedTestCases.length,
      noOuterwearTestCasesCount,
    },
    people: verifiedPeople,
    garments: verifiedGarments,
    outfits: verifiedOutfits,
    testCases: verifiedTestCases,
    specialSheets,
  };

  const manifestPath = path.join(args.datasetDir, 'manifest.json');
  fs.writeFileSync(manifestPath, `${JSON.stringify(manifest, null, 2)}\n`, 'utf8');
  console.log(`[assemble_dataset] SUCCESS: wrote ${path.relative(REPO_ROOT, manifestPath)}`);
  console.log(`[assemble_dataset] Summary: ${JSON.stringify(manifest.summary)}`);
}

main().catch((err) => {
  console.error(`[assemble_dataset] ERROR: ${err.message}`);
  process.exit(1);
});
