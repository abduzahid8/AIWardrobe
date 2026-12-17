#!/usr/bin/env node
import fs from 'node:fs';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import sharp from 'sharp';
import { renderMannequinSubjects } from '../mannequin-v2-bakeoff/render_3d_samples.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '../..');
const TOTAL_BUCKETS = 2 * 3 * 3 * 3 * 4;
const DEFAULT_OUT_DIR = path.join(__dirname, 'output', 'bank');
const SAMPLE_BUCKET_IDS = [
  'm_h0_sh0_wt0_b0',
  'm_h1_sh1_wt1_b1',
  'm_h2_sh2_wt2_b3',
  'f_h0_sh0_wt0_b0',
  'f_h1_sh1_wt1_b2',
  'f_h2_sh2_wt2_b3',
];
const HEIGHT_SCALES = [0.91, 1, 1.08];
const SHOULDER_SCALES = [0.82, 1, 1.18];
const WAIST_SCALES = [0.76, 1, 1.28];
const BUILD_PROFILES = [
  { chestX: 0.88, chestZ: 0.9, bustZ: 0.015, waistZ: 0.88, hipX: 0.9, hipZ: 0.9, thighX: 0.88, armScale: 0.88 },
  { chestX: 1, chestZ: 1, bustZ: 0.025, waistZ: 1, hipX: 1, hipZ: 1, thighX: 1, armScale: 1 },
  { chestX: 1.16, chestZ: 1.12, bustZ: 0.04, waistZ: 0.96, hipX: 1.06, hipZ: 1.08, thighX: 1.08, armScale: 1.12 },
  { chestX: 1.22, chestZ: 1.24, bustZ: 0.05, waistZ: 1.3, hipX: 1.22, hipZ: 1.2, thighX: 1.22, armScale: 1.18 },
];

function parseArgs(argv) {
  let all = false;
  let limit = SAMPLE_BUCKET_IDS.length;
  let outputDir = DEFAULT_OUT_DIR;
  for (let i = 0; i < argv.length; i += 1) {
    if (argv[i] === '--all') {
      all = true;
      continue;
    }
    if (argv[i] === '--limit') {
      limit = Number(argv[++i]);
      if (!Number.isInteger(limit) || limit < 1 || limit > TOTAL_BUCKETS) {
        throw new Error(`--limit must be an integer from 1 to ${TOTAL_BUCKETS}`);
      }
      continue;
    }
    if (argv[i] === '--out') {
      const value = argv[++i];
      if (!value) throw new Error('--out requires a directory path');
      outputDir = path.resolve(value);
      continue;
    }
    throw new Error(`Unknown argument: ${argv[i]}`);
  }
  if (all && argv.includes('--limit')) throw new Error('Use either --all or --limit, not both');
  return { all, limit, outputDir };
}

function createCanonicalBuckets() {
  const buckets = [];
  for (const [genderIndex, gender] of ['male', 'female'].entries()) {
    for (let height = 0; height < HEIGHT_SCALES.length; height += 1) {
      for (let shoulders = 0; shoulders < SHOULDER_SCALES.length; shoulders += 1) {
        for (let waist = 0; waist < WAIST_SCALES.length; waist += 1) {
          for (let build = 0; build < BUILD_PROFILES.length; build += 1) {
            const profile = BUILD_PROFILES[build];
            const bucketId = `${genderIndex === 0 ? 'm' : 'f'}_h${height}_sh${shoulders}_wt${waist}_b${build}`;
            buckets.push({
              id: bucketId,
              bucketId,
              label: `${gender} h${height} shoulder${shoulders} waist${waist} build${build}`,
              gender,
              deform: {
                heightScale: HEIGHT_SCALES[height],
                shoulderX: SHOULDER_SCALES[shoulders],
                chestX: profile.chestX,
                chestZ: profile.chestZ,
                bustZ: gender === 'female' ? profile.bustZ : 0,
                waistX: WAIST_SCALES[waist],
                waistZ: profile.waistZ,
                hipX: profile.hipX,
                hipZ: profile.hipZ,
                thighX: profile.thighX,
                armScale: profile.armScale,
              },
            });
          }
        }
      }
    }
  }
  if (buckets.length !== TOTAL_BUCKETS || new Set(buckets.map(({ bucketId }) => bucketId)).size !== TOTAL_BUCKETS) {
    throw new Error('Canonical bucket generator did not produce 216 unique IDs');
  }
  return buckets;
}

function precomputeKeypoints({ subjects, outputDir }) {
  const python = process.env.FASHN_PYTHON || path.join(ROOT, 'scripts/mannequin-v2-bakeoff/.venv-fashn/bin/python');
  const script = path.join(__dirname, 'precompute_dwpose.py');
  const source = process.env.FASHN_VTON_SOURCE || path.join(ROOT, 'scripts/mannequin-v2-bakeoff/.fashn-vton-1.5/src');
  const weights = process.env.FASHN_DWPOSE_WEIGHTS || path.join(ROOT, 'scripts/mannequin-v2-bakeoff/output/fashn_vton_15/weights/dwpose');
  if (!fs.existsSync(python)) throw new Error(`FASHN Python not found: ${python}. Set FASHN_PYTHON.`);
  if (!fs.existsSync(source)) throw new Error(`FASHN source not found: ${source}. Set FASHN_VTON_SOURCE.`);
  if (!fs.existsSync(weights)) throw new Error(`DWPose ONNX weights not found: ${weights}. Set FASHN_DWPOSE_WEIGHTS.`);

  const env = {
    ...process.env,
    PYTHONPATH: [source, process.env.PYTHONPATH].filter(Boolean).join(path.delimiter),
  };
  const result = spawnSync(
    python,
    [script, '--input-dir', outputDir, '--weights-dir', weights],
    { stdio: 'inherit', env }
  );
  if (result.error) throw result.error;
  if (result.status !== 0) throw new Error(`DWPose precomputation failed with exit code ${result.status}`);
  return subjects.map(({ bucketId }) => path.join(outputDir, bucketId, 'front_dwpose.json'));
}

async function writeSampleContactSheet(buckets, outputDir) {
  const columns = 3;
  const tileWidth = 320;
  const tileHeight = 440;
  const imageWidth = 150;
  const imageHeight = 200;
  const rows = Math.ceil(buckets.length / columns);
  const composites = [];
  for (const [index, bucket] of buckets.entries()) {
    const x = (index % columns) * tileWidth;
    const y = Math.floor(index / columns) * tileHeight;
    const render = await sharp(bucket.frontPath).resize(imageWidth, imageHeight).png().toBuffer();
    const mask = await sharp(bucket.maskPath).resize(imageWidth, imageHeight).png().toBuffer();
    composites.push({ input: render, left: x + 7, top: y + 42 });
    composites.push({ input: mask, left: x + 163, top: y + 42 });
  }
  const labels = buckets.map((bucket, index) => {
    const x = (index % columns) * tileWidth;
    const y = Math.floor(index / columns) * tileHeight;
    return `<text x="${x + 8}" y="${y + 22}" fill="#f3f4f6" font-family="Arial,sans-serif" font-size="13">${bucket.bucketId}</text>
      <text x="${x + 8}" y="${y + 34}" fill="#a5b4c8" font-family="Arial,sans-serif" font-size="10">Front RGB</text>
      <text x="${x + 164}" y="${y + 34}" fill="#a5b4c8" font-family="Arial,sans-serif" font-size="10">3D semantic mask</text>`;
  }).join('');
  const width = columns * tileWidth;
  const height = rows * tileHeight;
  const overlay = Buffer.from(`<svg width="${width}" height="${height}" xmlns="http://www.w3.org/2000/svg"><rect width="100%" height="100%" fill="#17181b"/>${labels}</svg>`);
  const contactPath = path.join(outputDir, 'sample_contact_sheet.png');
  await sharp({ create: { width, height, channels: 4, background: '#17181b' } })
    .composite([{ input: overlay, left: 0, top: 0 }, ...composites])
    .png()
    .toFile(contactPath);
  return contactPath;
}

async function main() {
  const { all, limit, outputDir } = parseArgs(process.argv.slice(2));
  const canonical = createCanonicalBuckets();
  const byId = new Map(canonical.map((bucket) => [bucket.bucketId, bucket]));
  const selected = all
    ? canonical
    : [...SAMPLE_BUCKET_IDS.map((id) => byId.get(id)), ...canonical.filter(({ bucketId }) => !SAMPLE_BUCKET_IDS.includes(bucketId))]
        .slice(0, limit);
  fs.mkdirSync(outputDir, { recursive: true });

  const rendered = await renderMannequinSubjects(selected, outputDir, { directoryKey: 'bucketId' });
  const keypointPaths = precomputeKeypoints({ subjects: rendered, outputDir });
  const contactSheetPath = rendered.length <= 6 ? await writeSampleContactSheet(rendered, outputDir) : null;
  const manifest = {
    schemaVersion: 'mannequin-bank/v1',
    generatedAt: new Date().toISOString(),
    totalCanonicalBuckets: TOTAL_BUCKETS,
    renderedBucketCount: rendered.length,
    complete: rendered.length === TOTAL_BUCKETS,
    renderSize: { width: 768, height: 1024 },
    renderSource: 'assets/models/mannequin_male.glb, smoothly deformed by canonical body bucket',
    poseKeypointSource: 'FASHN VTON v1.5 DWPose / YOLOX ONNX; Apache-2.0 components',
    sampleContactSheet: contactSheetPath,
    buckets: rendered.map((bucket, index) => ({
      ...bucket,
      keypointsPath: keypointPaths[index],
    })),
  };
  const manifestPath = path.join(outputDir, 'manifest.json');
  fs.writeFileSync(manifestPath, `${JSON.stringify(manifest, null, 2)}\n`);
  console.log(`Saved ${rendered.length}/${TOTAL_BUCKETS} mannequin buckets to ${outputDir}`);
  if (contactSheetPath) console.log(`Six-bucket visual QA sheet: ${contactSheetPath}`);
  console.log(`Manifest: ${manifestPath}`);
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
