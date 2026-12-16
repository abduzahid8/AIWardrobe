#!/usr/bin/env node
/**
 * End-to-End Mannequin Try-On Benchmark & Contact-Sheet Generator (R3 & R4)
 *
 * Exercises the real backend services (`mannequinDeriver.js` & `mannequinRenderer.js`)
 * across all test cases in `scripts/mannequin-eval/dataset/manifest.json`:
 *   - Cold run (caches cleared before each test case)
 *   - Warm run (caches populated immediately after cold run)
 *   - Saves rendered PNGs and 3-panel side-by-side contact sheets (`tc_01.png`–`tc_22.png`):
 *     [Uploaded Real Photo | Derived Parametric Mannequin | Dressed Mannequin]
 *   - Generates `cross_body_comparison.png` (same outfits across 4 distinct real body types)
 *   - Generates `layering_progression.png` (bare -> single garment -> 2pc -> 3pc -> 4pc layering)
 *
 * Writes:
 *   - scripts/mannequin-eval/output/benchmark_results.json
 *   - scripts/mannequin-eval/output/renders/<tc_id>.png
 *   - scripts/mannequin-eval/output/contact_sheets/<tc_id>.png
 *   - scripts/mannequin-eval/output/contact_sheets/cross_body_comparison.png
 *   - scripts/mannequin-eval/output/contact_sheets/layering_progression.png
 */

import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';
import sharp from 'sharp';
import {
  deriveMannequinFromPhoto,
  clearDerivationCache,
} from '../../backend/api/services/mannequinDeriver.js';
import {
  renderMannequinSvg,
  renderMultiGarmentTryOn,
  clearRendererCaches,
} from '../../backend/api/services/mannequinRenderer.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..', '..');

const PRIOR_BASELINE = {
  sequentialSd15TotalMs: { min: 72000, max: 96000, label: 'Sequential SD1.5 + IP-Adapter (Modal T4 GPU, 3-4 items)' },
  fusedV2V3TotalMs: { typical: 11000, label: 'Fused VTON v2/v3 (Modal T4 GPU)' },
  budgetMs: {
    deriveColdP50: 1500,
    deriveColdP95: 3500,
    renderColdP50: 600,
    renderColdP95: 1500,
    endToEndColdMax: 5000,
    endToEndWarmMax: 1500,
  },
};

function round2(v) {
  return Math.round(v * 100) / 100;
}

function sha256Hex(buffer) {
  return crypto.createHash('sha256').update(buffer).digest('hex');
}

function escapeXml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function truncateText(str, maxChars) {
  const s = String(str ?? '');
  if (s.length <= maxChars) return s;
  return `${s.slice(0, Math.max(0, maxChars - 1))}…`;
}

function summarizeLatencies(values) {
  if (!values.length) return { count: 0, min: 0, p50: 0, p95: 0, max: 0, mean: 0 };
  const sorted = [...values].sort((a, b) => a - b);
  const pct = (p) => {
    const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil((p / 100) * sorted.length) - 1));
    return round2(sorted[idx]);
  };
  const sum = sorted.reduce((a, b) => a + b, 0);
  return {
    count: sorted.length,
    min: round2(sorted[0]),
    p50: pct(50),
    p95: pct(95),
    max: round2(sorted[sorted.length - 1]),
    mean: round2(sum / sorted.length),
  };
}

function toRenderGarments(garments) {
  return (garments || []).map((g) => ({
    id: g.id,
    name: g.name,
    slot: g.slot,
    category: g.category,
    subCategory: g.subCategory,
    fitIntent: g.fitIntent,
    tuckPolicy: g.tuckPolicy,
    imageUri: path.resolve(REPO_ROOT, g.imageUri),
  }));
}

async function buildContactSheet({
  tc,
  personPathAbs,
  mannequinSpec,
  dressedBuffer,
  coldTimings,
  warmTimings,
  outPath,
}) {
  const panelW = 400;
  const panelH = 534;
  const headerH = 104;
  const footerH = 38;
  const totalW = panelW * 3;
  const totalH = headerH + panelH + footerH;

  const mannequinSvg = renderMannequinSvg(mannequinSpec, 768, 1024);

  const [photoPanel, mannequinPanel, dressedPanel] = await Promise.all([
    sharp(personPathAbs)
      .rotate()
      .resize(panelW, panelH, { fit: 'contain', background: { r: 242, g: 240, b: 235, alpha: 1 } })
      .png()
      .toBuffer(),
    sharp(Buffer.from(mannequinSvg))
      .resize(panelW, panelH, { fit: 'contain', background: { r: 246, g: 244, b: 240, alpha: 1 } })
      .png()
      .toBuffer(),
    sharp(dressedBuffer)
      .resize(panelW, panelH, { fit: 'contain', background: { r: 246, g: 244, b: 240, alpha: 1 } })
      .png()
      .toBuffer(),
  ]);

  const hasOuterwear = tc.garments.some((g) => g.slot === 'layer');
  const unknownsText = mannequinSpec.unknowns?.length
    ? `Unknowns: ${mannequinSpec.unknowns.join(', ')}`
    : 'Unknowns: none';

  const titleLine = truncateText(
    `${tc.id} | ${tc.personId} -> ${tc.outfitId} (${tc.garments.length} items${hasOuterwear ? '' : ', no outerwear'})`,
    115
  );
  const specLine = truncateText(
    `Expected: ${tc.expectedBodyType} / ${tc.expectedPoseType} / ${tc.expectedFraming}  |  Derived: ${mannequinSpec.bodyType} (${mannequinSpec.genderPresentation}) / ${mannequinSpec.pose?.type} / ${mannequinSpec.pose?.framing}`,
    155
  );
  const metricLine = truncateText(
    `Ratios: S/H=${mannequinSpec.proportions?.shoulderToHipRatio}  W/H=${mannequinSpec.proportions?.waistToHipRatio}  |  Skin=${mannequinSpec.appearance?.skinToneHex}  |  Conf=${mannequinSpec.confidence?.overall} (${mannequinSpec.confidence?.score})  |  ${unknownsText}`,
    158
  );
  const timingLine = truncateText(
    `Latency: Cold=${coldTimings.totalMs}ms (derive=${coldTimings.deriveMs}ms, render=${coldTimings.renderMs}ms)  |  Warm=${warmTimings.totalMs}ms  |  Slots: ${tc.garments.map((g) => g.slot).join(' + ')}`,
    155
  );

  const headerSvg = Buffer.from(
    `<svg xmlns="http://www.w3.org/2000/svg" width="${totalW}" height="${headerH}">
      <rect width="${totalW}" height="${headerH}" fill="#171717"/>
      <text x="16" y="24" font-family="sans-serif" font-size="15" font-weight="bold" fill="#FFFFFF">${escapeXml(titleLine)}</text>
      <text x="16" y="46" font-family="sans-serif" font-size="12" fill="#E5E7EB">${escapeXml(specLine)}</text>
      <text x="16" y="68" font-family="sans-serif" font-size="12" fill="#93C5FD">${escapeXml(metricLine)}</text>
      <text x="16" y="90" font-family="sans-serif" font-size="12" fill="#A7F3D0">${escapeXml(timingLine)}</text>
    </svg>`
  );

  const footerSvg = Buffer.from(
    `<svg xmlns="http://www.w3.org/2000/svg" width="${totalW}" height="${footerH}">
      <rect width="${totalW}" height="${footerH}" fill="#262626"/>
      <line x1="${panelW}" y1="0" x2="${panelW}" y2="${footerH}" stroke="#404040" stroke-width="1"/>
      <line x1="${panelW * 2}" y1="0" x2="${panelW * 2}" y2="${footerH}" stroke="#404040" stroke-width="1"/>
      <text x="${Math.round(panelW * 0.5)}" y="24" text-anchor="middle" font-family="sans-serif" font-size="13" font-weight="bold" fill="#F9FAFB">1. Uploaded Real Photo</text>
      <text x="${Math.round(panelW * 1.5)}" y="24" text-anchor="middle" font-family="sans-serif" font-size="13" font-weight="bold" fill="#F9FAFB">2. Derived Parametric Mannequin</text>
      <text x="${Math.round(panelW * 2.5)}" y="24" text-anchor="middle" font-family="sans-serif" font-size="13" font-weight="bold" fill="#F9FAFB">${escapeXml(`3. Dressed Mannequin (${tc.garments.length} garments)`)}</text>
    </svg>`
  );

  const dividerSvg = Buffer.from(
    `<svg xmlns="http://www.w3.org/2000/svg" width="${totalW}" height="${panelH}">
      <line x1="${panelW}" y1="0" x2="${panelW}" y2="${panelH}" stroke="#D6D3CD" stroke-width="1"/>
      <line x1="${panelW * 2}" y1="0" x2="${panelW * 2}" y2="${panelH}" stroke="#D6D3CD" stroke-width="1"/>
    </svg>`
  );

  await sharp({
    create: {
      width: totalW,
      height: totalH,
      channels: 4,
      background: { r: 235, g: 232, b: 226, alpha: 1 },
    },
  })
    .composite([
      { input: headerSvg, left: 0, top: 0 },
      { input: photoPanel, left: 0, top: headerH },
      { input: mannequinPanel, left: panelW, top: headerH },
      { input: dressedPanel, left: panelW * 2, top: headerH },
      { input: dividerSvg, left: 0, top: headerH },
      { input: footerSvg, left: 0, top: headerH + panelH },
    ])
    .png({ compressionLevel: 6 })
    .toFile(outPath);
}

/**
 * Render the exact same outfits side-by-side across 4 distinct real people
 * so visual & parametric body-fit adaptation can be inspected immediately.
 */
async function buildCrossBodyComparisonSheet({ config, outPath }) {
  const people = config?.people || [];
  const outfits = config?.outfits || [];
  if (people.length === 0 || outfits.length === 0) {
    return null;
  }

  const colCount = people.length;
  const colW = 320;
  const panelW = 300;
  const panelH = 400;
  const padX = Math.floor((colW - panelW) / 2);
  const headerH = 68;
  const rowBannerH = 30;
  const subLabelH = 26;
  const rowTotalH = rowBannerH + panelH + subLabelH;

  // Row 0: Source Photo, Row 1: Bare Mannequin, Row 2..N: Same Outfit Comparisons
  const totalRows = 2 + outfits.length;
  const totalW = colW * colCount;
  const totalH = headerH + totalRows * rowTotalH;

  const derivedByPerson = [];
  for (const person of people) {
    const personAbs = path.resolve(REPO_ROOT, person.localPath);
    const derived = await deriveMannequinFromPhoto(
      { photoUrl: personAbs },
      { allowLocalFiles: true, useVlmRefinement: false }
    );
    const bareSvg = renderMannequinSvg(derived.mannequinSpec, 768, 1024);
    const [photoTile, bareTile] = await Promise.all([
      sharp(personAbs)
        .rotate()
        .resize(panelW, panelH, { fit: 'contain', background: { r: 242, g: 240, b: 235, alpha: 1 } })
        .png()
        .toBuffer(),
      sharp(Buffer.from(bareSvg))
        .resize(panelW, panelH, { fit: 'contain', background: { r: 246, g: 244, b: 240, alpha: 1 } })
        .png()
        .toBuffer(),
    ]);
    derivedByPerson.push({
      person,
      mannequinSpec: derived.mannequinSpec,
      photoTile,
      bareTile,
    });
  }

  const composites = [];

  const titleSvg = Buffer.from(
    `<svg xmlns="http://www.w3.org/2000/svg" width="${totalW}" height="${headerH}">
      <rect width="${totalW}" height="${headerH}" fill="#171717"/>
      <text x="16" y="28" font-family="sans-serif" font-size="18" font-weight="bold" fill="#FFFFFF">Cross-Body Fit Comparison — Identical Outfits Across 4 Distinct Real Subjects</text>
      <text x="16" y="52" font-family="sans-serif" font-size="12" fill="#93C5FD">${escapeXml(
        `Subjects: ${people.map((p) => `${p.id} (${p.expectedBodyType})`).join('  |  ')}`
      )}</text>
    </svg>`
  );
  composites.push({ input: titleSvg, left: 0, top: 0 });

  const makeRowBanner = (text, bg = '#262626') =>
    Buffer.from(
      `<svg xmlns="http://www.w3.org/2000/svg" width="${totalW}" height="${rowBannerH}">
        <rect width="${totalW}" height="${rowBannerH}" fill="${bg}"/>
        <text x="16" y="20" font-family="sans-serif" font-size="13" font-weight="bold" fill="#F9FAFB">${escapeXml(truncateText(text, 150))}</text>
      </svg>`
    );

  const makeSubLabelStrip = (labels) =>
    Buffer.from(
      `<svg xmlns="http://www.w3.org/2000/svg" width="${totalW}" height="${subLabelH}">
        <rect width="${totalW}" height="${subLabelH}" fill="#ECE9E2"/>
        ${labels
          .map(
            (lbl, idx) =>
              `<text x="${idx * colW + Math.round(colW / 2)}" y="17" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#1F2937">${escapeXml(truncateText(lbl, 46))}</text>`
          )
          .join('')}
      </svg>`
    );

  // Row 0: Source Photos
  const row0Top = headerH;
  composites.push({ input: makeRowBanner('Row 1: Real Subject Photos (Ground Truth Proportions & Skin Tone)'), left: 0, top: row0Top });
  derivedByPerson.forEach((entry, idx) => {
    composites.push({ input: entry.photoTile, left: idx * colW + padX, top: row0Top + rowBannerH });
  });
  composites.push({
    input: makeSubLabelStrip(
      derivedByPerson.map((e) => `${e.person.id} (${e.person.expectedBodyType}, ${e.person.expectedGenderPresentation})`)
    ),
    left: 0,
    top: row0Top + rowBannerH + panelH,
  });

  // Row 1: Derived Bare Mannequins
  const row1Top = headerH + rowTotalH;
  composites.push({ input: makeRowBanner('Row 2: Derived Parametric Studio Mannequins (Bare Silhouette Comparison)'), left: 0, top: row1Top });
  derivedByPerson.forEach((entry, idx) => {
    composites.push({ input: entry.bareTile, left: idx * colW + padX, top: row1Top + rowBannerH });
  });
  composites.push({
    input: makeSubLabelStrip(
      derivedByPerson.map((e) => {
        const s = e.mannequinSpec;
        return `${s.bodyType} | S/H=${s.proportions.shoulderToHipRatio} W/H=${s.proportions.waistToHipRatio} | ${s.appearance.skinToneHex}`;
      })
    ),
    left: 0,
    top: row1Top + rowBannerH + panelH,
  });

  // Row 2..N: Each outfit rendered identically across all 4 subjects
  const outfitMetrics = [];
  for (let oIdx = 0; oIdx < outfits.length; oIdx += 1) {
    const outfit = outfits[oIdx];
    const rowTop = headerH + (2 + oIdx) * rowTotalH;
    const renderGarments = toRenderGarments(outfit.garments);
    const kindTag = outfit.hasOuterwear ? 'Tailored / Layered' : 'No Outerwear';

    composites.push({
      input: makeRowBanner(`Row ${3 + oIdx} (${kindTag}): ${outfit.name} [${outfit.slots.join(' + ')}]`, oIdx % 2 === 0 ? '#1F2937' : '#262626'),
      left: 0,
      top: rowTop,
    });

    const perPerson = [];
    const subLabels = [];
    for (let pIdx = 0; pIdx < derivedByPerson.length; pIdx += 1) {
      const entry = derivedByPerson[pIdx];
      const t0 = performance.now();
      const rendered = await renderMultiGarmentTryOn(
        {
          mannequinSpec: entry.mannequinSpec,
          garments: renderGarments,
          outputWidth: 768,
          outputHeight: 1024,
          includePlacements: true,
        },
        { allowLocalFiles: true, includeBuffer: true }
      );
      const renderMs = round2(performance.now() - t0);

      const tile = await sharp(rendered.buffer)
        .resize(panelW, panelH, { fit: 'contain', background: { r: 246, g: 244, b: 240, alpha: 1 } })
        .png()
        .toBuffer();

      composites.push({ input: tile, left: pIdx * colW + padX, top: rowTop + rowBannerH });

      const upperPlacement =
        rendered.placements.find((pl) => pl.slot === 'layer') ||
        rendered.placements.find((pl) => pl.slot === 'top');
      const bottomPlacement = rendered.placements.find((pl) => pl.slot === 'bottom');
      const upperW = upperPlacement ? Math.round(upperPlacement.targetBox.width) : null;
      const botW = bottomPlacement ? Math.round(bottomPlacement.targetBox.width) : null;

      subLabels.push(
        `${upperPlacement?.slot || 'top'} W=${upperW ?? '-'}px | bot W=${botW ?? '-'}px | ${renderMs}ms`
      );
      perPerson.push({
        personId: entry.person.id,
        derivedBodyType: entry.mannequinSpec.bodyType,
        shoulderWidthRatio: entry.mannequinSpec.proportions.shoulderWidthRatio,
        waistWidthRatio: entry.mannequinSpec.proportions.waistWidthRatio,
        hipWidthRatio: entry.mannequinSpec.proportions.hipWidthRatio,
        renderMs,
        pngSha256: sha256Hex(rendered.buffer),
        upperBoxWidthPx: upperW,
        bottomBoxWidthPx: botW,
        placements: rendered.placements,
      });
    }

    composites.push({
      input: makeSubLabelStrip(subLabels),
      left: 0,
      top: rowTop + rowBannerH + panelH,
    });

    outfitMetrics.push({
      outfitId: outfit.id,
      outfitName: outfit.name,
      hasOuterwear: Boolean(outfit.hasOuterwear),
      garmentIds: outfit.garmentIds,
      perPerson,
    });
  }

  // Subtle vertical dividers between the 4 person columns
  const colDividerLines = [];
  for (let c = 1; c < colCount; c += 1) {
    colDividerLines.push(`<line x1="${c * colW}" y1="${headerH}" x2="${c * colW}" y2="${totalH}" stroke="#D6D3CD" stroke-width="1"/>`);
  }
  composites.push({
    input: Buffer.from(`<svg xmlns="http://www.w3.org/2000/svg" width="${totalW}" height="${totalH}">${colDividerLines.join('')}</svg>`),
    left: 0,
    top: 0,
  });

  await sharp({
    create: {
      width: totalW,
      height: totalH,
      channels: 4,
      background: { r: 246, g: 244, b: 240, alpha: 1 },
    },
  })
    .composite(composites)
    .png({ compressionLevel: 6 })
    .toFile(outPath);

  return {
    contactSheetPath: path.relative(REPO_ROOT, outPath),
    width: totalW,
    height: totalH,
    people: derivedByPerson.map((e) => ({
      personId: e.person.id,
      expectedBodyType: e.person.expectedBodyType,
      derivedBodyType: e.mannequinSpec.bodyType,
      shoulderToHipRatio: e.mannequinSpec.proportions.shoulderToHipRatio,
      waistToHipRatio: e.mannequinSpec.proportions.waistToHipRatio,
      skinToneHex: e.mannequinSpec.appearance.skinToneHex,
    })),
    outfits: outfitMetrics,
  };
}

/**
 * Render single-garment & incremental layering progression contact sheet:
 * bare derived mannequin -> +bottom / single-top -> 2-piece -> 3-piece -> full 4-piece.
 */
async function buildLayeringProgressionSheet({ config, outPath }) {
  const tracks = config?.tracks || [];
  if (tracks.length === 0) {
    return null;
  }

  const colCount = Math.max(...tracks.map((t) => (t.stages || []).length));
  const colW = 320;
  const panelW = 300;
  const panelH = 400;
  const padX = Math.floor((colW - panelW) / 2);
  const headerH = 68;
  const trackBannerH = 34;
  const subLabelH = 38;
  const trackTotalH = trackBannerH + panelH + subLabelH;

  const totalW = colW * colCount;
  const totalH = headerH + tracks.length * trackTotalH;
  const composites = [];

  composites.push({
    input: Buffer.from(
      `<svg xmlns="http://www.w3.org/2000/svg" width="${totalW}" height="${headerH}">
        <rect width="${totalW}" height="${headerH}" fill="#171717"/>
        <text x="16" y="28" font-family="sans-serif" font-size="18" font-weight="bold" fill="#FFFFFF">Single-Garment &amp; Incremental Layering Progression</text>
        <text x="16" y="52" font-family="sans-serif" font-size="12" fill="#A7F3D0">Verifies bare mannequin, single bottom/top isolation, 2-piece no-outerwear, 3-piece layering, and full 4-piece outfits.</text>
      </svg>`
    ),
    left: 0,
    top: 0,
  });

  const trackSummaries = [];

  for (let tIdx = 0; tIdx < tracks.length; tIdx += 1) {
    const track = tracks[tIdx];
    const trackTop = headerH + tIdx * trackTotalH;
    const personAbs = path.resolve(REPO_ROOT, track.person.localPath);
    const derived = await deriveMannequinFromPhoto(
      { photoUrl: personAbs },
      { allowLocalFiles: true, useVlmRefinement: false }
    );
    const spec = derived.mannequinSpec;

    const bannerText = `${track.label}  |  Derived: ${spec.bodyType}, S/H=${spec.proportions.shoulderToHipRatio}, W/H=${spec.proportions.waistToHipRatio}, Skin=${spec.appearance.skinToneHex}`;
    composites.push({
      input: Buffer.from(
        `<svg xmlns="http://www.w3.org/2000/svg" width="${totalW}" height="${trackBannerH}">
          <rect width="${totalW}" height="${trackBannerH}" fill="${tIdx % 2 === 0 ? '#1F2937' : '#262626'}"/>
          <text x="16" y="22" font-family="sans-serif" font-size="13" font-weight="bold" fill="#F9FAFB">${escapeXml(truncateText(bannerText, 185))}</text>
        </svg>`
      ),
      left: 0,
      top: trackTop,
    });

    const stageRecords = [];
    const labelParts = [];

    for (let sIdx = 0; sIdx < track.stages.length; sIdx += 1) {
      const stage = track.stages[sIdx];
      let outBuf = null;
      let renderMs = 0;
      let zOrder = [];
      let placementsCount = 0;

      if (stage.garments.length === 0) {
        const t0 = performance.now();
        const svg = renderMannequinSvg(spec, 768, 1024);
        outBuf = await sharp(Buffer.from(svg)).png().toBuffer();
        renderMs = round2(performance.now() - t0);
      } else {
        const t0 = performance.now();
        const rendered = await renderMultiGarmentTryOn(
          {
            mannequinSpec: spec,
            garments: toRenderGarments(stage.garments),
            outputWidth: 768,
            outputHeight: 1024,
            includePlacements: true,
          },
          { allowLocalFiles: true, includeBuffer: true }
        );
        renderMs = round2(performance.now() - t0);
        outBuf = rendered.buffer;
        zOrder = rendered.zOrder || [];
        placementsCount = (rendered.placements || []).length;
      }

      const tile = await sharp(outBuf)
        .resize(panelW, panelH, { fit: 'contain', background: { r: 246, g: 244, b: 240, alpha: 1 } })
        .png()
        .toBuffer();

      composites.push({
        input: tile,
        left: sIdx * colW + padX,
        top: trackTop + trackBannerH,
      });

      const cx = sIdx * colW + Math.round(colW / 2);
      const slotsLine = zOrder.length ? `${zOrder.join(' -> ')} (${renderMs}ms)` : `bare SVG (${renderMs}ms)`;
      labelParts.push(
        `<text x="${cx}" y="15" text-anchor="middle" font-family="sans-serif" font-size="12" font-weight="bold" fill="#111827">${escapeXml(truncateText(stage.label, 38))}</text>`,
        `<text x="${cx}" y="31" text-anchor="middle" font-family="sans-serif" font-size="10.5" fill="#4B5563">${escapeXml(truncateText(slotsLine, 46))}</text>`
      );

      stageRecords.push({
        label: stage.label,
        garmentIds: stage.garmentIds,
        zOrder,
        placementsCount,
        renderMs,
        pngSha256: sha256Hex(outBuf),
      });
    }

    composites.push({
      input: Buffer.from(
        `<svg xmlns="http://www.w3.org/2000/svg" width="${totalW}" height="${subLabelH}">
          <rect width="${totalW}" height="${subLabelH}" fill="#ECE9E2"/>
          ${labelParts.join('')}
        </svg>`
      ),
      left: 0,
      top: trackTop + trackBannerH + panelH,
    });

    trackSummaries.push({
      id: track.id,
      label: track.label,
      personId: track.person.id,
      derivedBodyType: spec.bodyType,
      stages: stageRecords,
    });
  }

  const colDividerLines = [];
  for (let c = 1; c < colCount; c += 1) {
    colDividerLines.push(`<line x1="${c * colW}" y1="${headerH}" x2="${c * colW}" y2="${totalH}" stroke="#D6D3CD" stroke-width="1"/>`);
  }
  composites.push({
    input: Buffer.from(`<svg xmlns="http://www.w3.org/2000/svg" width="${totalW}" height="${totalH}">${colDividerLines.join('')}</svg>`),
    left: 0,
    top: 0,
  });

  await sharp({
    create: {
      width: totalW,
      height: totalH,
      channels: 4,
      background: { r: 246, g: 244, b: 240, alpha: 1 },
    },
  })
    .composite(composites)
    .png({ compressionLevel: 6 })
    .toFile(outPath);

  return {
    contactSheetPath: path.relative(REPO_ROOT, outPath),
    width: totalW,
    height: totalH,
    tracks: trackSummaries,
  };
}

async function main() {
  const manifestPath = path.join(__dirname, 'dataset', 'manifest.json');
  if (!fs.existsSync(manifestPath)) {
    throw new Error(`Dataset manifest missing at ${manifestPath}. Run assemble_dataset.mjs first.`);
  }

  const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
  const testCases = manifest.testCases || [];
  if (testCases.length < 15 || (manifest.people || []).length < 10) {
    throw new Error(`Invalid dataset manifest: people=${(manifest.people || []).length}, testCases=${testCases.length}`);
  }

  const outputDir = path.join(__dirname, 'output');
  const rendersDir = path.join(outputDir, 'renders');
  const sheetsDir = path.join(outputDir, 'contact_sheets');
  fs.mkdirSync(rendersDir, { recursive: true });
  fs.mkdirSync(sheetsDir, { recursive: true });

  const results = [];
  console.log(`[run_e2e_benchmark] Running ${testCases.length} end-to-end test cases (cold + warm)...`);

  for (const tc of testCases) {
    const personAbs = path.resolve(REPO_ROOT, tc.personPath);
    const garmentsForRender = toRenderGarments(tc.garments);

    // 1. Cold run: clear all caches before deriving and rendering
    clearDerivationCache();
    clearRendererCaches();

    let coldErr = null;
    let deriveCold = null;
    let renderCold = null;
    let deriveColdMs = 0;
    let renderColdMs = 0;

    let deriveWarm = null;
    let renderWarm = null;
    let deriveWarmMs = 0;
    let renderWarmMs = 0;

    let renderPathRel = null;
    let contactSheetPathRel = null;

    try {
      const td0 = performance.now();
      deriveCold = await deriveMannequinFromPhoto(
        { photoUrl: personAbs },
        { allowLocalFiles: true, useVlmRefinement: false }
      );
      deriveColdMs = round2(performance.now() - td0);

      const tr0 = performance.now();
      renderCold = await renderMultiGarmentTryOn(
        {
          mannequinSpec: deriveCold.mannequinSpec,
          garments: garmentsForRender,
          outputWidth: 768,
          outputHeight: 1024,
          includePlacements: true,
        },
        { allowLocalFiles: true, includeBuffer: true }
      );
      renderColdMs = round2(performance.now() - tr0);

      // 2. Warm run: immediate replay using populated caches
      const tdw0 = performance.now();
      deriveWarm = await deriveMannequinFromPhoto(
        { photoUrl: personAbs },
        { allowLocalFiles: true, useVlmRefinement: false }
      );
      deriveWarmMs = round2(performance.now() - tdw0);

      const trw0 = performance.now();
      renderWarm = await renderMultiGarmentTryOn(
        {
          mannequinSpec: deriveWarm.mannequinSpec,
          garments: garmentsForRender,
          outputWidth: 768,
          outputHeight: 1024,
          includePlacements: true,
        },
        { allowLocalFiles: true, includeBuffer: false }
      );
      renderWarmMs = round2(performance.now() - trw0);

      const renderOutAbs = path.join(rendersDir, `${tc.id}.png`);
      fs.writeFileSync(renderOutAbs, renderCold.buffer);
      renderPathRel = path.relative(REPO_ROOT, renderOutAbs);

      const sheetOutAbs = path.join(sheetsDir, `${tc.id}.png`);
      await buildContactSheet({
        tc,
        personPathAbs: personAbs,
        mannequinSpec: deriveCold.mannequinSpec,
        dressedBuffer: renderCold.buffer,
        coldTimings: {
          deriveMs: deriveColdMs,
          renderMs: renderColdMs,
          totalMs: round2(deriveColdMs + renderColdMs),
        },
        warmTimings: {
          deriveMs: deriveWarmMs,
          renderMs: renderWarmMs,
          totalMs: round2(deriveWarmMs + renderWarmMs),
        },
        outPath: sheetOutAbs,
      });
      contactSheetPathRel = path.relative(REPO_ROOT, sheetOutAbs);
    } catch (err) {
      coldErr = err?.message || String(err);
    }

    const coldTotalMs = round2(deriveColdMs + renderColdMs);
    const warmTotalMs = round2(deriveWarmMs + renderWarmMs);

    const record = {
      id: tc.id,
      personId: tc.personId,
      outfitId: tc.outfitId,
      personPath: tc.personPath,
      expected: {
        bodyType: tc.expectedBodyType,
        framing: tc.expectedFraming,
        poseType: tc.expectedPoseType,
        genderPresentation: tc.expectedGenderPresentation,
        shoulderToHipBucket: tc.shoulderToHipBucket,
      },
      garmentIds: tc.garments.map((g) => g.id),
      garmentSlots: tc.garments.map((g) => g.slot),
      hasOuterwear: tc.garments.some((g) => g.slot === 'layer'),
      error: coldErr,
      mannequinSpec: deriveCold?.mannequinSpec || null,
      zOrder: renderCold?.zOrder || [],
      placements: renderCold?.placements || [],
      renderWidth: renderCold?.width || null,
      renderHeight: renderCold?.height || null,
      renderPath: renderPathRel,
      contactSheetPath: contactSheetPathRel,
      cold: {
        deriveMs: deriveColdMs,
        renderMs: renderColdMs,
        totalMs: coldTotalMs,
        deriveServiceElapsedMs: deriveCold?.elapsedMs ?? null,
        renderDiagnostics: renderCold?.diagnostics || null,
      },
      warm: {
        deriveMs: deriveWarmMs,
        renderMs: renderWarmMs,
        totalMs: warmTotalMs,
        deriveCached: Boolean(deriveWarm?.cached),
        renderDiagnostics: renderWarm?.diagnostics || null,
      },
      warnings: renderCold?.diagnostics?.warnings || [],
      notes: tc.notes || '',
    };

    results.push(record);
    const status = coldErr
      ? `FAIL (${coldErr})`
      : `OK cold=${coldTotalMs}ms (d=${deriveColdMs} r=${renderColdMs}) warm=${warmTotalMs}ms -> ${deriveCold.mannequinSpec.bodyType}/${deriveCold.mannequinSpec.pose.type} skin=${deriveCold.mannequinSpec.appearance?.skinToneHex}`;
    console.log(`  [${tc.id}] ${status}`);
  }

  // Generate special visual audit sheets (after cold/warm benchmark timings complete)
  clearDerivationCache();
  clearRendererCaches();
  const specialSheetsOutput = {};

  if (manifest.specialSheets?.crossBodyComparison) {
    const cbOutPath = path.join(sheetsDir, 'cross_body_comparison.png');
    console.log('[run_e2e_benchmark] Generating cross_body_comparison.png...');
    specialSheetsOutput.crossBodyComparison = await buildCrossBodyComparisonSheet({
      config: manifest.specialSheets.crossBodyComparison,
      outPath: cbOutPath,
    });
    console.log(`  [OK] Wrote ${specialSheetsOutput.crossBodyComparison.contactSheetPath} (${specialSheetsOutput.crossBodyComparison.width}x${specialSheetsOutput.crossBodyComparison.height})`);
  }

  if (manifest.specialSheets?.layeringProgression) {
    const lpOutPath = path.join(sheetsDir, 'layering_progression.png');
    console.log('[run_e2e_benchmark] Generating layering_progression.png...');
    specialSheetsOutput.layeringProgression = await buildLayeringProgressionSheet({
      config: manifest.specialSheets.layeringProgression,
      outPath: lpOutPath,
    });
    console.log(`  [OK] Wrote ${specialSheetsOutput.layeringProgression.contactSheetPath} (${specialSheetsOutput.layeringProgression.width}x${specialSheetsOutput.layeringProgression.height})`);
  }

  const okResults = results.filter((r) => !r.error);
  const coldDeriveStats = summarizeLatencies(okResults.map((r) => r.cold.deriveMs));
  const coldRenderStats = summarizeLatencies(okResults.map((r) => r.cold.renderMs));
  const coldTotalStats = summarizeLatencies(okResults.map((r) => r.cold.totalMs));
  const warmDeriveStats = summarizeLatencies(okResults.map((r) => r.warm.deriveMs));
  const warmRenderStats = summarizeLatencies(okResults.map((r) => r.warm.renderMs));
  const warmTotalStats = summarizeLatencies(okResults.map((r) => r.warm.totalMs));

  const payload = {
    schemaVersion: 'mannequin-eval-benchmark/v1',
    executedAt: new Date().toISOString(),
    nodeVersion: process.version,
    platform: `${process.platform}-${process.arch}`,
    datasetSummary: manifest.summary,
    priorBaseline: PRIOR_BASELINE,
    summary: {
      totalCases: results.length,
      completedCases: okResults.length,
      failedCases: results.length - okResults.length,
      noOuterwearCases: results.filter((r) => !r.hasOuterwear).length,
      latencyMs: {
        cold: {
          derive: coldDeriveStats,
          render: coldRenderStats,
          total: coldTotalStats,
        },
        warm: {
          derive: warmDeriveStats,
          render: warmRenderStats,
          total: warmTotalStats,
        },
      },
      speedupVsBaseline: {
        coldP50VsFused11s: coldTotalStats.p50 > 0 ? round2(11000 / coldTotalStats.p50) : null,
        coldP50VsSequential72s: coldTotalStats.p50 > 0 ? round2(72000 / coldTotalStats.p50) : null,
        warmP50VsFused11s: warmTotalStats.p50 > 0 ? round2(11000 / warmTotalStats.p50) : null,
        warmP50VsSequential72s: warmTotalStats.p50 > 0 ? round2(72000 / warmTotalStats.p50) : null,
      },
    },
    results,
    specialSheets: specialSheetsOutput,
  };

  const outJsonPath = path.join(outputDir, 'benchmark_results.json');
  fs.writeFileSync(outJsonPath, `${JSON.stringify(payload, null, 2)}\n`, 'utf8');
  console.log(`[run_e2e_benchmark] Wrote ${path.relative(REPO_ROOT, outJsonPath)}`);
  console.log(
    `[run_e2e_benchmark] Cold p50=${coldTotalStats.p50}ms p95=${coldTotalStats.p95}ms | Warm p50=${warmTotalStats.p50}ms p95=${warmTotalStats.p95}ms | Speedup vs 11s fused=${payload.summary.speedupVsBaseline.coldP50VsFused11s}x (cold), ${payload.summary.speedupVsBaseline.warmP50VsFused11s}x (warm)`
  );

  if (payload.summary.failedCases > 0) {
    process.exit(1);
  }
}

main().catch((err) => {
  console.error(`[run_e2e_benchmark] FATAL: ${err.message}`);
  process.exit(1);
});
