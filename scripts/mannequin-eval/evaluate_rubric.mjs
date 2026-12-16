#!/usr/bin/env node
/**
 * Automated Criterion 3 Validator & Unscored Rubric Template Generator (R4)
 *
 * STRICT EVALUATOR SEPARATION:
 *   - Automatically validates ONLY Criterion 3 (MannequinSpec schema/finite coordinates,
 *     output PNG integrity, garment placement & z-order completeness, latency budgets,
 *     contact sheet generation, and special cross-body / layering sheet integrity).
 *   - Outputs an UNSCORED rubric template (`rubric_template.json` & `rubric_template.md`)
 *     for Criteria 1 & 2 (`criterion1Score: null`, `criterion2Score: null`).
 *   - NEVER auto-scores Criteria 1 or 2; an independent evaluator must visually inspect
 *     every contact sheet and record Criteria 1 & 2 scores.
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import sharp from 'sharp';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..', '..');

const COLD_BUDGET_MS = 5000;
const WARM_BUDGET_MS = 1500;

const REQUIRED_LANDMARKS = [
  'crown',
  'chin',
  'neckBase',
  'leftShoulder',
  'rightShoulder',
  'chestCenter',
  'leftWaist',
  'rightWaist',
  'leftHip',
  'rightHip',
  'pelvisCenter',
  'leftElbow',
  'rightElbow',
  'leftWrist',
  'rightWrist',
  'leftKnee',
  'rightKnee',
  'leftAnkle',
  'rightAnkle',
  'leftFoot',
  'rightFoot',
];

const REQUIRED_PROPORTIONS = [
  'silhouetteAspectRatio',
  'shoulderWidthRatio',
  'chestWidthRatio',
  'waistWidthRatio',
  'hipWidthRatio',
  'thighWidthRatio',
  'headHeightRatio',
  'torsoLengthRatio',
  'legLengthRatio',
  'armLengthRatio',
  'shoulderToHipRatio',
  'waistToHipRatio',
  'shoulderTiltDeg',
];

const VALID_BODY_TYPES = new Set(['ectomorph', 'average', 'mesomorph', 'endomorph', 'hourglass', 'pear']);
const VALID_POSE_TYPES = new Set(['front_standing', 'three_quarter', 'relaxed_asymmetric', 'upper_body_only', 'unknown']);
const VALID_FRAMINGS = new Set(['full_body', 'three_quarter_body', 'upper_body', 'unknown']);
const VALID_GENDERS = new Set(['male', 'female', 'neutral']);

function validateMannequinSpec(spec) {
  const issues = [];
  if (!spec || typeof spec !== 'object') {
    return { valid: false, issues: ['Missing mannequinSpec'] };
  }
  if (spec.schemaVersion !== 'mannequin-spec/v1') {
    issues.push(`Unexpected schemaVersion: ${spec.schemaVersion}`);
  }
  if (!VALID_BODY_TYPES.has(spec.bodyType)) {
    issues.push(`Invalid bodyType: ${spec.bodyType}`);
  }
  if (!VALID_GENDERS.has(spec.genderPresentation)) {
    issues.push(`Invalid genderPresentation: ${spec.genderPresentation}`);
  }
  if (!spec.pose || !VALID_POSE_TYPES.has(spec.pose.type) || !VALID_FRAMINGS.has(spec.pose.framing)) {
    issues.push(`Invalid pose metadata: ${JSON.stringify(spec.pose)}`);
  }
  if (!Number.isFinite(spec.pose?.facingAngleDeg)) {
    issues.push('Non-finite pose.facingAngleDeg');
  }

  for (const key of REQUIRED_LANDMARKS) {
    const pt = spec.landmarks?.[key];
    if (!pt || !Number.isFinite(pt.x) || !Number.isFinite(pt.y)) {
      issues.push(`Landmark ${key} missing or NaN`);
    } else if (pt.x < 0 || pt.x > 1 || pt.y < 0 || pt.y > 1) {
      issues.push(`Landmark ${key} out of [0,1] range: (${pt.x}, ${pt.y})`);
    }
  }

  for (const key of REQUIRED_PROPORTIONS) {
    const val = spec.proportions?.[key];
    if (!Number.isFinite(val)) {
      issues.push(`Proportion ${key} missing or NaN`);
    }
  }

  if (!spec.confidence || !Number.isFinite(spec.confidence.score) || spec.confidence.score < 0 || spec.confidence.score > 1) {
    issues.push(`Invalid confidence.score: ${spec.confidence?.score}`);
  }

  return { valid: issues.length === 0, issues };
}

function validatePlacements(record, expectedWidth, expectedHeight) {
  const issues = [];
  const placements = record.placements || [];
  const requestedIds = record.garmentIds || [];

  if (placements.length !== requestedIds.length) {
    issues.push(`Expected ${requestedIds.length} placements, got ${placements.length}`);
  }

  const placedIds = new Set(placements.map((p) => p.garmentId));
  for (const gid of requestedIds) {
    if (!placedIds.has(gid)) {
      issues.push(`Missing placement for garment ${gid}`);
    }
  }

  let prevZ = -Infinity;
  for (const p of placements) {
    const box = p.targetBox;
    if (
      !box ||
      !Number.isFinite(box.x) ||
      !Number.isFinite(box.y) ||
      !Number.isFinite(box.width) ||
      !Number.isFinite(box.height)
    ) {
      issues.push(`Non-finite targetBox for ${p.garmentId}`);
      continue;
    }
    if (box.width <= 0 || box.height <= 0) {
      issues.push(`Non-positive box size for ${p.garmentId}: ${box.width}x${box.height}`);
    }
    if (box.x < 0 || box.y < 0 || box.x + box.width > expectedWidth || box.y + box.height > expectedHeight) {
      issues.push(
        `Out-of-bounds targetBox for ${p.garmentId}: (${box.x},${box.y},${box.width},${box.height}) on ${expectedWidth}x${expectedHeight}`
      );
    }
    if (!Number.isFinite(p.scaleX) || p.scaleX <= 0 || !Number.isFinite(p.scaleY) || p.scaleY <= 0) {
      issues.push(`Invalid scale for ${p.garmentId}: (${p.scaleX}, ${p.scaleY})`);
    }
    if (!Number.isFinite(p.zIndex) || p.zIndex < prevZ) {
      issues.push(`Non-monotonic zIndex for ${p.garmentId}: ${p.zIndex} after ${prevZ}`);
    }
    prevZ = p.zIndex;
  }

  return { valid: issues.length === 0, issues };
}

async function validatePngFile(relPath, expectedW = null, expectedH = null) {
  const issues = [];
  if (!relPath) return { valid: false, issues: ['Missing file path'] };
  const abs = path.resolve(REPO_ROOT, relPath);
  if (!fs.existsSync(abs)) {
    return { valid: false, issues: [`File not found: ${relPath}`] };
  }
  try {
    const buf = fs.readFileSync(abs);
    if (buf.length < 1024) {
      issues.push(`Suspiciously small PNG (${buf.length} bytes): ${relPath}`);
    }
    const img = sharp(buf);
    const meta = await img.metadata();
    if (meta.format !== 'png') {
      issues.push(`Expected PNG format, got ${meta.format}`);
    }
    if (expectedW && meta.width !== expectedW) {
      issues.push(`Width mismatch: expected ${expectedW}, got ${meta.width}`);
    }
    if (expectedH && meta.height !== expectedH) {
      issues.push(`Height mismatch: expected ${expectedH}, got ${meta.height}`);
    }
    const stats = await img.stats();
    const maxStdev = Math.max(...stats.channels.slice(0, 3).map((c) => c.stdev || 0));
    if (maxStdev < 5) {
      issues.push(`Output image appears blank (max RGB stdev=${maxStdev.toFixed(2)})`);
    }
  } catch (err) {
    issues.push(`PNG decode error: ${err.message}`);
  }
  return { valid: issues.length === 0, issues };
}

async function validateSpecialSheets(specialSheets) {
  const results = {};

  // 1. Cross-body comparison sheet
  const cb = specialSheets?.crossBodyComparison;
  if (!cb) {
    results.crossBodyComparison = { valid: false, issues: ['Missing crossBodyComparison metadata in benchmark_results.json'] };
  } else {
    const issues = [];
    const pngCheck = await validatePngFile(cb.contactSheetPath);
    issues.push(...pngCheck.issues);
    if ((cb.people || []).length < 4) {
      issues.push(`Expected >= 4 subjects in cross_body_comparison, got ${(cb.people || []).length}`);
    }
    for (const outfit of cb.outfits || []) {
      const uniqueHashes = new Set((outfit.perPerson || []).map((p) => p.pngSha256).filter(Boolean));
      if (uniqueHashes.size < (outfit.perPerson || []).length) {
        issues.push(`crossBodyComparison.${outfit.outfitId}: duplicate render hashes across distinct bodies`);
      }
      const upperWidths = new Set((outfit.perPerson || []).map((p) => p.upperBoxWidthPx).filter(Number.isFinite));
      const bottomWidths = new Set((outfit.perPerson || []).map((p) => p.bottomBoxWidthPx).filter(Number.isFinite));
      if (upperWidths.size < 2 && bottomWidths.size < 2) {
        issues.push(`crossBodyComparison.${outfit.outfitId}: garment boxes show zero width adaptation across bodies`);
      }
    }
    results.crossBodyComparison = {
      valid: issues.length === 0,
      contactSheetPath: cb.contactSheetPath,
      subjectsCount: (cb.people || []).length,
      outfitsCount: (cb.outfits || []).length,
      issues,
    };
  }

  // 2. Layering progression sheet
  const lp = specialSheets?.layeringProgression;
  if (!lp) {
    results.layeringProgression = { valid: false, issues: ['Missing layeringProgression metadata in benchmark_results.json'] };
  } else {
    const issues = [];
    const pngCheck = await validatePngFile(lp.contactSheetPath);
    issues.push(...pngCheck.issues);
    for (const track of lp.tracks || []) {
      const stageHashes = new Set();
      for (const stage of track.stages || []) {
        if (stage.placementsCount !== (stage.garmentIds || []).length) {
          issues.push(
            `layeringProgression.${track.id} "${stage.label}": expected ${stage.garmentIds.length} placements, got ${stage.placementsCount}`
          );
        }
        if (stage.pngSha256) stageHashes.add(stage.pngSha256);
      }
      if (stageHashes.size < (track.stages || []).length) {
        issues.push(`layeringProgression.${track.id}: non-distinct stage renders across incremental layering`);
      }
    }
    results.layeringProgression = {
      valid: issues.length === 0,
      contactSheetPath: lp.contactSheetPath,
      tracksCount: (lp.tracks || []).length,
      issues,
    };
  }

  return results;
}

async function main() {
  const outputDir = path.join(__dirname, 'output');
  const benchmarkPath = path.join(outputDir, 'benchmark_results.json');
  if (!fs.existsSync(benchmarkPath)) {
    throw new Error(`benchmark_results.json not found at ${benchmarkPath}. Run run_e2e_benchmark.mjs first.`);
  }

  const benchmark = JSON.parse(fs.readFileSync(benchmarkPath, 'utf8'));
  const records = benchmark.results || [];
  if (records.length === 0) {
    throw new Error('benchmark_results.json contains zero results.');
  }

  const criterion3Cases = [];
  const unscoredTemplateCases = [];

  for (const r of records) {
    const expectedW = r.renderWidth || 768;
    const expectedH = r.renderHeight || 1024;

    const specCheck = validateMannequinSpec(r.mannequinSpec);
    const placementCheck = validatePlacements(r, expectedW, expectedH);
    const renderPngCheck = await validatePngFile(r.renderPath, expectedW, expectedH);
    const contactSheetCheck = await validatePngFile(r.contactSheetPath);

    const coldMs = Number(r.cold?.totalMs);
    const warmMs = Number(r.warm?.totalMs);
    const coldWithinBudget = Number.isFinite(coldMs) && coldMs <= COLD_BUDGET_MS;
    const warmWithinBudget = Number.isFinite(warmMs) && warmMs <= WARM_BUDGET_MS;
    const latencyIssues = [];
    if (!coldWithinBudget) latencyIssues.push(`Cold latency ${coldMs}ms exceeds ${COLD_BUDGET_MS}ms budget`);
    if (!warmWithinBudget) latencyIssues.push(`Warm latency ${warmMs}ms exceeds ${WARM_BUDGET_MS}ms budget`);

    const allIssues = [
      ...(r.error ? [`Runtime error: ${r.error}`] : []),
      ...specCheck.issues,
      ...placementCheck.issues,
      ...renderPngCheck.issues,
      ...contactSheetCheck.issues,
      ...latencyIssues,
    ];

    const passed = !r.error && allIssues.length === 0;

    criterion3Cases.push({
      id: r.id,
      personId: r.personId,
      outfitId: r.outfitId,
      hasOuterwear: Boolean(r.hasOuterwear),
      criterion3Pass: passed,
      checks: {
        noRuntimeError: !r.error,
        specValid: specCheck.valid,
        placementsValid: placementCheck.valid,
        outputPngValid: renderPngCheck.valid,
        contactSheetValid: contactSheetCheck.valid,
        coldWithinBudget,
        warmWithinBudget,
      },
      timingsMs: {
        coldTotal: coldMs,
        warmTotal: warmMs,
      },
      issues: allIssues,
    });

    // Strict Evaluator Separation: Criteria 1 & 2 MUST remain unscored (null)
    unscoredTemplateCases.push({
      id: r.id,
      personId: r.personId,
      outfitId: r.outfitId,
      hasOuterwear: Boolean(r.hasOuterwear),
      contactSheetPath: r.contactSheetPath,
      expected: r.expected,
      derivedSummary: r.mannequinSpec
        ? {
            bodyType: r.mannequinSpec.bodyType,
            genderPresentation: r.mannequinSpec.genderPresentation,
            poseType: r.mannequinSpec.pose?.type,
            framing: r.mannequinSpec.pose?.framing,
            shoulderToHipRatio: r.mannequinSpec.proportions?.shoulderToHipRatio,
            waistToHipRatio: r.mannequinSpec.proportions?.waistToHipRatio,
            skinToneHex: r.mannequinSpec.appearance?.skinToneHex,
            confidenceOverall: r.mannequinSpec.confidence?.overall,
            confidenceScore: r.mannequinSpec.confidence?.score,
            unknowns: r.mannequinSpec.unknowns,
          }
        : null,
      zOrder: r.zOrder,
      criterion3Pass: passed,
      criterion1Score: null,
      criterion2Score: null,
      evaluatorNotes: '',
    });
  }

  const specialSheetsValidation = await validateSpecialSheets(benchmark.specialSheets);
  const specialSheetsPassed = Object.values(specialSheetsValidation).every((s) => s.valid);

  const passedCount = criterion3Cases.filter((c) => c.criterion3Pass).length;
  const allPassed = passedCount === criterion3Cases.length && specialSheetsPassed;

  const criterion3Report = {
    schemaVersion: 'mannequin-eval-criterion3/v1',
    evaluatedAt: new Date().toISOString(),
    budgetsMs: {
      coldMax: COLD_BUDGET_MS,
      warmMax: WARM_BUDGET_MS,
    },
    summary: {
      totalCases: criterion3Cases.length,
      passedCases: passedCount,
      failedCases: criterion3Cases.length - passedCount,
      noOuterwearCases: criterion3Cases.filter((c) => !c.hasOuterwear).length,
      passRatePct: Math.round((passedCount / criterion3Cases.length) * 10000) / 100,
      specialSheetsPassed,
      allPassed,
      benchmarkLatencyMs: benchmark.summary?.latencyMs || null,
      speedupVsBaseline: benchmark.summary?.speedupVsBaseline || null,
    },
    cases: criterion3Cases,
    specialSheets: specialSheetsValidation,
  };

  const rubricTemplate = {
    schemaVersion: 'mannequin-eval-rubric-template/v1',
    generatedAt: new Date().toISOString(),
    instructions:
      'UNSCORED TEMPLATE. An independent evaluator (separate from the implementer) must visually inspect every contactSheetPath (tc_01..tc_22, cross_body_comparison.png, and layering_progression.png) and populate criterion1Score (0-3), criterion2Score (0-3), and evaluatorNotes.',
    rubricScale: {
      criterion1: 'Derived Mannequin Spec Consistency with Visible Proportions (0=Broken, 1=Poor, 2=Acceptable, 3=Accurate; Pass >= 2)',
      criterion2: 'Garment Alignment, Layering & Fit Quality (0=Broken, 1=Defective, 2=Minor Defect, 3=Clean; Pass >= 2)',
    },
    reviewerId: null,
    reviewedAt: null,
    cases: unscoredTemplateCases,
    specialSheets: [
      {
        id: 'cross_body_comparison',
        contactSheetPath: specialSheetsValidation.crossBodyComparison?.contactSheetPath || null,
        criterion3Pass: Boolean(specialSheetsValidation.crossBodyComparison?.valid),
        visualFitAdaptationScore: null,
        evaluatorNotes: '',
      },
      {
        id: 'layering_progression',
        contactSheetPath: specialSheetsValidation.layeringProgression?.contactSheetPath || null,
        criterion3Pass: Boolean(specialSheetsValidation.layeringProgression?.valid),
        visualLayeringScore: null,
        evaluatorNotes: '',
      },
    ],
  };

  const mdLines = [
    '# Mannequin Try-On Independent Evaluation Template (Unscored)',
    '',
    '> **Evaluator Separation Notice:** Automated Criterion 3 checks are recorded below. Criteria 1 and 2 are intentionally left unscored (`[ ]`) for independent visual inspection of every contact sheet.',
    '',
    `- **Total Cases:** ${criterion3Cases.length} (${criterion3Report.summary.noOuterwearCases} no-outerwear cases)`,
    `- **Criterion 3 Automated Pass:** ${passedCount}/${criterion3Cases.length} (${criterion3Report.summary.passRatePct}%) | Special Sheets: ${specialSheetsPassed ? 'PASS' : 'FAIL'}`,
    `- **Cold Latency:** p50=${benchmark.summary?.latencyMs?.cold?.total?.p50}ms, p95=${benchmark.summary?.latencyMs?.cold?.total?.p95}ms (budget <= ${COLD_BUDGET_MS}ms)`,
    `- **Warm Latency:** p50=${benchmark.summary?.latencyMs?.warm?.total?.p50}ms, p95=${benchmark.summary?.latencyMs?.warm?.total?.p95}ms (budget <= ${WARM_BUDGET_MS}ms)`,
    '',
    '## Per-Case Contact Sheets (`tc_01`–`tc_22`)',
    '',
    '| Case | Contact Sheet | Expected (Build / Pose / Framing) | Derived (Build / Pose / Framing / Skin / Conf) | C3 | C1 (0-3) | C2 (0-3) | Evaluator Notes |',
    '|---|---|---|---|---|---|---|---|',
    ...unscoredTemplateCases.map((c) => {
      const exp = `${c.expected.bodyType} / ${c.expected.poseType} / ${c.expected.framing}`;
      const der = c.derivedSummary
        ? `${c.derivedSummary.bodyType} / ${c.derivedSummary.poseType} / ${c.derivedSummary.framing} / ${c.derivedSummary.skinToneHex} / ${c.derivedSummary.confidenceOverall}(${c.derivedSummary.confidenceScore})`
        : 'ERROR';
      return `| ${c.id} | \`${c.contactSheetPath}\` | ${exp} | ${der} | ${c.criterion3Pass ? 'PASS' : 'FAIL'} | [ ] | [ ] | |`;
    }),
    '',
    '## Special Comparison & Layering Contact Sheets',
    '',
    '| Sheet | Contact Sheet Path | C3 | Independent Visual Grade | Evaluator Notes |',
    '|---|---|---|---|---|',
    ...rubricTemplate.specialSheets.map(
      (s) => `| \`${s.id}\` | \`${s.contactSheetPath}\` | ${s.criterion3Pass ? 'PASS' : 'FAIL'} | [ ] | |`
    ),
    '',
  ];

  const c3Path = path.join(outputDir, 'criterion3_report.json');
  const tplJsonPath = path.join(outputDir, 'rubric_template.json');
  const tplMdPath = path.join(outputDir, 'rubric_template.md');

  fs.writeFileSync(c3Path, `${JSON.stringify(criterion3Report, null, 2)}\n`, 'utf8');
  fs.writeFileSync(tplJsonPath, `${JSON.stringify(rubricTemplate, null, 2)}\n`, 'utf8');
  fs.writeFileSync(tplMdPath, mdLines.join('\n'), 'utf8');

  console.log(
    `[evaluate_rubric] Criterion 3: ${passedCount}/${criterion3Cases.length} PASSED (${criterion3Report.summary.passRatePct}%) | Special sheets: ${specialSheetsPassed ? 'PASS' : 'FAIL'}`
  );
  console.log(`[evaluate_rubric] Wrote ${path.relative(REPO_ROOT, c3Path)}`);
  console.log(`[evaluate_rubric] Wrote unscored ${path.relative(REPO_ROOT, tplJsonPath)} & ${path.relative(REPO_ROOT, tplMdPath)}`);

  if (!criterion3Report.summary.allPassed) {
    for (const c of criterion3Cases.filter((x) => !x.criterion3Pass)) {
      console.error(`  [FAIL] ${c.id}: ${c.issues.join('; ')}`);
    }
    for (const [k, v] of Object.entries(specialSheetsValidation)) {
      if (!v.valid) console.error(`  [FAIL] specialSheets.${k}: ${v.issues.join('; ')}`);
    }
    process.exit(1);
  }
}

main().catch((err) => {
  console.error(`[evaluate_rubric] FATAL: ${err.message}`);
  process.exit(1);
});
