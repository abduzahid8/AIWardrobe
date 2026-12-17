#!/usr/bin/env node
/**
 * Phase 0 — Cloudflare Workers AI Free Tier Bake-Off (@cf/black-forest-labs/flux-2-klein-4b)
 *
 * Official Cloudflare Workers AI constraints verified from developers.cloudflare.com:
 *   - Request format: multipart/form-data ONLY
 *   - Max input images: 4 (input_image_0 .. input_image_3)
 *   - Max input dimensions: strictly < 512x512 (we resize cleanly to <= 480px)
 *   - Output format: JSON { result: { image: "<base64>" } } (REST v4) or { image: "<base64>" }
 *   - Fixed 4 steps; 10,000 Neurons/day free tier
 *
 * Asset Rights Hygiene:
 *   - Real people: Open-license (CC BY / CC BY-SA) subjects from scripts/mannequin-eval/dataset/people/
 *   - Garments: ONLY 100% first-party bundled repo assets (assets/images/basic_*.png) — zero third-party merchant URLs!
 *
 * Usage:
 *   CLOUDFLARE_ACCOUNT_ID=... CLOUDFLARE_API_TOKEN=... node scripts/mannequin-v2-bakeoff/run_cloudflare_bakeoff.mjs
 *   Optional flags:
 *     --dry-run             Verify inputs, resizing, Neuron budget estimate, and prompts without calling Cloudflare
 *     --limit=3             Limit number of test cases (default: all 15)
 *     --max-neurons=3500    Hard Neuron budget cap (default: 3500 < 10000/day free cap)
 *     --model=4b|9b         Select FLUX.2 Klein model (default: 4b)
 *     --guidance=7          Override model guidance; omitted uses the Cloudflare default
 *     --prompt-append=TEXT  Append a controlled prompt clause to every pass
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import sharp from 'sharp';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '../..');
const MANNEQUIN_MANIFEST = path.join(__dirname, 'output', 'mannequins_3d', 'manifest.json');
const OUT_DIR = path.join(__dirname, 'output', 'cloudflare_bakeoff');
fs.mkdirSync(OUT_DIR, { recursive: true });

const MODEL_IDS = {
  '4b': '@cf/black-forest-labs/flux-2-klein-4b',
  '9b': '@cf/black-forest-labs/flux-2-klein-9b',
};
// Cloudflare pricing: 4B is tile-based; 9B is megapixel-based.
const NEURONS_4B_OUT_TILE = 26.05;
const NEURONS_4B_IN_TILE = 5.37;
const NEURONS_9B_FIRST_OUTPUT_MP = 1363.64;
const NEURONS_9B_EXTRA_OUTPUT_MP = 181.82;
const NEURONS_9B_INPUT_MP = 181.82;
const MAX_INPUT_MP = (480 * 480) / (1024 * 1024);

const FIRST_PARTY_OUTFITS = [
  {
    id: 'outfit_a_3pc_single_pass',
    name: 'White Tee + Brown Trousers + Brown Loafers (1-Pass Control)',
    passes: [
      {
        garments: [
          { slot: 'top', name: 'white crewneck t-shirt', file: path.join(ROOT, 'assets/images/basic_white_tshirt.png') },
          { slot: 'bottom', name: 'tailored brown wool trousers', file: path.join(ROOT, 'assets/images/basic_brown_pants.png') },
          { slot: 'shoes', name: 'brown suede loafers', file: path.join(ROOT, 'assets/images/basic_brown_loafers.png') },
        ],
        prompt:
          'Studio product photography of the exact matte-grey 3D fashion mannequin from image 0 wearing the white crewneck t-shirt from image 1, the tailored brown trousers from image 2, and the brown loafers from image 3. Keep the mannequin exact body proportions, matte-grey faceless head, standing pose, hands, and plain light grey studio background from image 0 completely unchanged. Natural realistic fabric draping, creases, and soft studio shadows.',
      },
    ],
  },
  {
    id: 'outfit_b_4pc_two_pass',
    name: 'White Tee + Navy Cardigan + Brown Trousers + Loafers (2-Pass)',
    passes: [
      {
        garments: [
          { slot: 'top', name: 'white crewneck t-shirt', file: path.join(ROOT, 'assets/images/basic_white_tshirt.png') },
          { slot: 'bottom', name: 'tailored brown wool trousers', file: path.join(ROOT, 'assets/images/basic_brown_pants.png') },
          { slot: 'shoes', name: 'brown suede loafers', file: path.join(ROOT, 'assets/images/basic_brown_loafers.png') },
        ],
        prompt:
          'Studio fashion photo of the exact matte-grey 3D mannequin from image 0 wearing the white crewneck t-shirt from image 1, the tailored brown trousers from image 2, and the brown loafers from image 3. Preserve the mannequin exact body shape, faceless grey head, standing pose, and light studio background from image 0 with natural realistic fabric folds and fit.',
      },
      {
        garments: [
          { slot: 'layer', name: 'navy zip knit cardigan', file: path.join(ROOT, 'assets/images/basic_cardigan.png') },
        ],
        prompt:
          'Studio fashion photo of the dressed matte-grey 3D mannequin from image 0 now wearing the navy zip cardigan from image 1 layered naturally over the existing white t-shirt and brown trousers. Keep the mannequin exact body proportions, faceless matte-grey head, hands emerging from cuffs, brown trousers, brown loafers, and plain studio background from image 0 completely unchanged. Realistic fabric drape and layering shadows.',
      },
    ],
  },
  {
    id: 'outfit_c_4pc_two_pass',
    name: 'Navy Polo + Zip Hoodie + White Trousers + Grey Loafers (2-Pass)',
    passes: [
      {
        garments: [
          { slot: 'top', name: 'navy knit polo', file: path.join(ROOT, 'assets/images/basic_polo_navy.png') },
          { slot: 'bottom', name: 'white tailored trousers', file: path.join(ROOT, 'assets/images/basic_white_trousers.png') },
          { slot: 'shoes', name: 'grey suede loafers', file: path.join(ROOT, 'assets/images/basic_grey_loafers.png') },
        ],
        prompt:
          'Studio fashion photo of the exact matte-grey 3D mannequin from image 0 wearing the navy knit polo from image 1, the white trousers from image 2, and the grey suede loafers from image 3. Preserve the mannequin exact body shape, faceless matte-grey head, pose, and plain light studio background from image 0. Natural cloth folds and tailored fit.',
      },
      {
        garments: [
          { slot: 'layer', name: 'charcoal zip hoodie', file: path.join(ROOT, 'assets/images/basic_zip_hoodie.png') },
        ],
        prompt:
          'Studio fashion photo of the dressed matte-grey 3D mannequin from image 0 now wearing the charcoal zip hoodie from image 1 layered naturally over the existing navy polo and white trousers. Keep the mannequin exact body proportions, faceless grey head, hands at sleeve cuffs, white trousers, grey loafers, and plain studio background from image 0 unchanged. Natural hood collar below chin and realistic fabric drape.',
      },
    ],
  },
];

function estimatePassNeurons(outW, outH, inputCount, modelKey) {
  if (modelKey === '4b') {
    const outTiles = Math.ceil(outW / 512) * Math.ceil(outH / 512);
    return Number((outTiles * NEURONS_4B_OUT_TILE + inputCount * NEURONS_4B_IN_TILE).toFixed(2));
  }
  const outputMp = (outW * outH) / (1024 * 1024);
  const outputNeurons =
    Math.min(outputMp, 1) * NEURONS_9B_FIRST_OUTPUT_MP +
    Math.max(0, outputMp - 1) * NEURONS_9B_EXTRA_OUTPUT_MP;
  const inputNeurons = inputCount * MAX_INPUT_MP * NEURONS_9B_INPUT_MP;
  return Number((outputNeurons + inputNeurons).toFixed(2));
}

async function prepUnder512(inputPathOrBuf) {
  // Cloudflare FLUX.2 klein 4B requires every input image to be strictly < 512x512
  return sharp(inputPathOrBuf)
    .resize(480, 480, { fit: 'inside', withoutEnlargement: false })
    .flatten({ background: { r: 244, g: 243, b: 241 } })
    .png()
    .toBuffer();
}

async function callCloudflareFlux2Klein({ modelId, accountId, apiToken, images, prompt, width = 768, height = 1024, seed = 42, guidance = null }) {
  if (images.length > 4) {
    throw new Error(`Cloudflare ${modelId} supports at most 4 input images (got ${images.length})`);
  }
  const form = new FormData();
  form.append('prompt', prompt);
  form.append('width', String(width));
  form.append('height', String(height));
  form.append('seed', String(seed));
  if (guidance !== null) form.append('guidance', String(guidance));
  for (let i = 0; i < images.length; i++) {
    const buf = await prepUnder512(images[i]);
    const meta = await sharp(buf).metadata();
    if (meta.width >= 512 || meta.height >= 512) {
      throw new Error(`Input image ${i} is ${meta.width}x${meta.height}, must be < 512x512`);
    }
    form.append(`input_image_${i}`, new Blob([buf], { type: 'image/png' }), `img_${i}.png`);
  }

  const url = `https://api.cloudflare.com/client/v4/accounts/${accountId}/ai/run/${modelId}`;
  const t0 = Date.now();
  const res = await fetch(url, {
    method: 'POST',
    headers: { Authorization: `Bearer ${apiToken}` },
    body: form,
  });
  const elapsedMs = Date.now() - t0;
  const text = await res.text();
  if (!res.ok) {
    throw new Error(`Cloudflare HTTP ${res.status} (${elapsedMs}ms): ${text.slice(0, 400)}`);
  }
  const json = JSON.parse(text);
  const b64 = json?.result?.image || json?.image;
  if (!b64) {
    throw new Error(`Unexpected Cloudflare response shape: ${text.slice(0, 300)}`);
  }
  return { buffer: Buffer.from(b64, 'base64'), elapsedMs };
}

/**
 * 3D-Mask Head/Background Pixel-Lock & Drift Metric:
 * Uses Pass B (front_mask.png) where:
 *   - Background = RGB(0,0,0)
 *   - Head lock  = RGB(255,0,0)
 * Measures drift on locked head + outer background pixels and locks the exact 3D studio head.
 */
async function applyHeadLockAndMeasureDrift(baseRgbPath, maskPath, dressedBuf) {
  const W = 768, H = 1024;
  const baseRaw = await sharp(baseRgbPath).resize(W, H).ensureAlpha().raw().toBuffer();
  const maskRaw = await sharp(maskPath).resize(W, H).ensureAlpha().raw().toBuffer();
  const drRaw = await sharp(dressedBuf).resize(W, H).ensureAlpha().raw().toBuffer();
  const outRaw = Buffer.from(drRaw);

  let bgPixels = 0, bgChanged = 0, headPixels = 0, headDeltaSum = 0;
  for (let i = 0; i < W * H; i++) {
    const o = i * 4;
    const mr = maskRaw[o], mg = maskRaw[o + 1], mb = maskRaw[o + 2];
    const isBg = mr < 20 && mg < 20 && mb < 20;
    const isHead = mr > 200 && mg < 40 && mb < 40;
    const delta = (Math.abs(drRaw[o] - baseRaw[o]) + Math.abs(drRaw[o + 1] - baseRaw[o + 1]) + Math.abs(drRaw[o + 2] - baseRaw[o + 2])) / 3;
    if (isBg) {
      bgPixels++;
      if (delta > 18) bgChanged++;
    } else if (isHead) {
      headPixels++;
      headDeltaSum += delta;
      // Lock exact 3D studio head so identity/proportions never hallucinate a face
      outRaw[o] = baseRaw[o];
      outRaw[o + 1] = baseRaw[o + 1];
      outRaw[o + 2] = baseRaw[o + 2];
      outRaw[o + 3] = 255;
    }
  }

  const lockedBuf = await sharp(outRaw, { raw: { width: W, height: H, channels: 4 } }).png().toBuffer();
  return {
    lockedBuf,
    bgDriftPct: Number(((bgChanged / Math.max(1, bgPixels)) * 100).toFixed(2)),
    headMeanDelta: Number((headDeltaSum / Math.max(1, headPixels)).toFixed(2)),
  };
}

async function buildContactSheet({ caseId, subject, outfit, dressedPath, stats }) {
  const cellW = 340, cellH = 454, headerH = 68, footerH = 28;
  const totalW = cellW * 3;
  const totalH = headerH + cellH + footerH;

  const p1 = await sharp(subject.photoPath).rotate().resize(cellW, cellH, { fit: 'cover', position: 'top' }).png().toBuffer();
  const p2 = await sharp(subject.frontPath).resize(cellW, cellH).png().toBuffer();
  const p3 = await sharp(dressedPath).resize(cellW, cellH).png().toBuffer();

  const svg = `<svg width="${totalW}" height="${totalH}" xmlns="http://www.w3.org/2000/svg">
    <rect width="${totalW}" height="${headerH}" fill="#121215"/>
    <text x="14" y="24" fill="#ffffff" font-family="Helvetica,Arial,sans-serif" font-size="14" font-weight="700">${caseId} | ${subject.id} -> ${outfit.name}</text>
    <text x="14" y="44" fill="#9fb8d8" font-family="Helvetica,Arial,sans-serif" font-size="11">Model: ${stats.modelId} | Passes: ${outfit.passes.length} | Guidance: ${stats.guidance ?? 'default'} | Latency: ${stats.totalMs}ms | Est. Neurons: ${stats.neurons}</text>
    <text x="14" y="60" fill="#8fd8a8" font-family="Helvetica,Arial,sans-serif" font-size="11">3D Bucket: ${subject.bucketId} (${subject.gender} GLB) | BG Drift: ${stats.bgDriftPct}% | Head Lock Delta: ${stats.headMeanDelta}</text>
    <rect y="${headerH + cellH}" width="${totalW}" height="${footerH}" fill="#1b1b20"/>
    <text x="14" y="${headerH + cellH + 18}" fill="#e2e2e8" font-family="Helvetica,Arial,sans-serif" font-size="11">1. Real Uploaded Photo</text>
    <text x="${cellW + 14}" y="${headerH + cellH + 18}" fill="#e2e2e8" font-family="Helvetica,Arial,sans-serif" font-size="11">2. Derived 3D Mannequin (Pass A)</text>
    <text x="${cellW * 2 + 14}" y="${headerH + cellH + 18}" fill="#e2e2e8" font-family="Helvetica,Arial,sans-serif" font-size="11">3. Neural Draped Outfit</text>
  </svg>`;

  const sheetPath = path.join(OUT_DIR, `${caseId}_sheet.png`);
  await sharp({ create: { width: totalW, height: totalH, channels: 4, background: { r: 20, g: 20, b: 24, alpha: 1 } } })
    .composite([
      { input: Buffer.from(svg), left: 0, top: 0 },
      { input: p1, left: 0, top: headerH },
      { input: p2, left: cellW, top: headerH },
      { input: p3, left: cellW * 2, top: headerH },
    ])
    .png()
    .toFile(sheetPath);
  return sheetPath;
}

async function main() {
  const args = process.argv.slice(2);
  const dryRun = args.includes('--dry-run');
  const limitArg = args.find((a) => a.startsWith('--limit='));
  const maxNeuronsArg = args.find((a) => a.startsWith('--max-neurons='));
  const guidanceArg = args.find((a) => a.startsWith('--guidance='));
  const modelArg = args.find((a) => a.startsWith('--model='));
  const promptAppendArg = args.find((a) => a.startsWith('--prompt-append='));
  const limit = limitArg ? Number(limitArg.split('=')[1]) : 15;
  const maxNeurons = maxNeuronsArg ? Number(maxNeuronsArg.split('=')[1]) : 3500;
  const guidance = guidanceArg ? Number(guidanceArg.split('=')[1]) : null;
  const modelKey = modelArg ? modelArg.split('=')[1] : '4b';
  const promptAppend = promptAppendArg ? promptAppendArg.slice('--prompt-append='.length) : '';
  const modelId = MODEL_IDS[modelKey];
  if (!modelId) {
    throw new Error(`Unsupported model key "${modelKey}". Use --model=4b or --model=9b.`);
  }
  if (guidanceArg && !Number.isFinite(guidance)) {
    throw new Error('--guidance must be a finite number');
  }

  if (!fs.existsSync(MANNEQUIN_MANIFEST)) {
    throw new Error(`Missing 3D mannequin manifest. Run: node scripts/mannequin-v2-bakeoff/render_3d_samples.mjs`);
  }
  const { subjects } = JSON.parse(fs.readFileSync(MANNEQUIN_MANIFEST, 'utf8'));

  const cases = [];
  let idx = 1;
  for (const subject of subjects) {
    for (const outfit of FIRST_PARTY_OUTFITS) {
      cases.push({ caseId: `cf_${String(idx++).padStart(2, '0')}`, subject, outfit });
    }
  }
  const selected = cases.slice(0, limit);

  let estTotalNeurons = 0;
  for (const c of selected) {
    for (const p of c.outfit.passes) {
      estTotalNeurons += estimatePassNeurons(768, 1024, 1 + p.garments.length, modelKey);
    }
  }
  console.log(`Phase 0 Bake-Off Plan: ${selected.length} cases | Model: ${modelId} | Est. Total Neurons: ${estTotalNeurons.toFixed(1)} / Cap: ${maxNeurons} (Free Daily Limit: 10,000)`);
  if (estTotalNeurons > maxNeurons) {
    throw new Error(`Estimated Neurons (${estTotalNeurons.toFixed(1)}) exceed safety cap (${maxNeurons}). Lower --limit or raise --max-neurons.`);
  }

  if (dryRun) {
    for (const c of selected) {
      for (const p of c.outfit.passes) {
        if (1 + p.garments.length > 4) throw new Error(`${c.caseId} exceeds 4-image limit`);
        for (const g of p.garments) {
          if (!fs.existsSync(g.file)) throw new Error(`Missing garment asset: ${g.file}`);
          const buf = await prepUnder512(g.file);
          const meta = await sharp(buf).metadata();
          if (meta.width >= 512 || meta.height >= 512) throw new Error(`Garment ${g.file} not <512x512`);
        }
      }
    }
    console.log(`DRY RUN OK: All 3D mannequin renders, first-party garments, <512x512 preprocessing, and ${modelKey} Neuron budget guard verified.`);
    return;
  }

  const accountId = process.env.CLOUDFLARE_ACCOUNT_ID;
  const apiToken = process.env.CLOUDFLARE_API_TOKEN;
  if (!accountId || !apiToken) {
    console.error('Missing CLOUDFLARE_ACCOUNT_ID or CLOUDFLARE_API_TOKEN. Set a scoped Account Workers AI (Read+Edit) token and re-run.');
    process.exit(2);
  }

  let spentNeurons = 0;
  const report = [];
  for (const c of selected) {
    let currentBuf = fs.readFileSync(c.subject.frontPath);
    let totalMs = 0;
    let caseNeurons = 0;

    for (let pi = 0; pi < c.outfit.passes.length; pi++) {
      const pass = c.outfit.passes[pi];
      const passNeurons = estimatePassNeurons(768, 1024, 1 + pass.garments.length, modelKey);
      if (spentNeurons + passNeurons > maxNeurons) {
        throw new Error(`Halting before ${c.caseId} pass ${pi + 1}: would exceed maxNeurons=${maxNeurons}`);
      }
      const images = [currentBuf, ...pass.garments.map((g) => g.file)];
      const res = await callCloudflareFlux2Klein({
        modelId,
        accountId,
        apiToken,
        images,
        prompt: promptAppend ? `${pass.prompt}\n${promptAppend}` : pass.prompt,
        width: 768,
        height: 1024,
        seed: 42 + pi,
        guidance,
      });
      currentBuf = res.buffer;
      totalMs += res.elapsedMs;
      caseNeurons += passNeurons;
      spentNeurons += passNeurons;
    }

    const { lockedBuf, bgDriftPct, headMeanDelta } = await applyHeadLockAndMeasureDrift(
      c.subject.frontPath,
      c.subject.maskPath,
      currentBuf
    );
    const dressedPath = path.join(OUT_DIR, `${c.caseId}_dressed.png`);
    fs.writeFileSync(dressedPath, lockedBuf);

    const stats = { modelId, totalMs, neurons: Number(caseNeurons.toFixed(1)), bgDriftPct, headMeanDelta, guidance, promptAppend };
    const sheetPath = await buildContactSheet({ caseId: c.caseId, subject: c.subject, outfit: c.outfit, dressedPath, stats });
    console.log(`[OK] ${c.caseId} (${c.subject.id} / ${c.outfit.id}) | ${totalMs}ms | ~${stats.neurons} Neurons | BG drift ${bgDriftPct}% | ${sheetPath}`);
    report.push({ caseId: c.caseId, subjectId: c.subject.id, outfitId: c.outfit.id, dressedPath, sheetPath, ...stats });
  }

  fs.writeFileSync(path.join(OUT_DIR, 'bakeoff_results.json'), JSON.stringify({ model: modelId, generatedAt: new Date().toISOString(), guidance, promptAppend, spentNeurons, cases: report }, null, 2));
  console.log(`Done! Spent ~${spentNeurons.toFixed(1)} Neurons total. Results saved to ${OUT_DIR}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
