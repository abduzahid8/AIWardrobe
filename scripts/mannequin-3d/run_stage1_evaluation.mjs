#!/usr/bin/env node

import { createHash } from 'node:crypto';
import fs from 'node:fs/promises';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { deriveBodySpec3D } from '../../backend/api/services/stage1Deriver.js';

const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(scriptDir, '../..');
const datasetDir = path.join(repoRoot, 'scripts/mannequin-eval/dataset');
const peopleDir = path.join(datasetDir, 'people');
const bankDir = path.join(scriptDir, 'output/bank');
const outputPath = path.join(scriptDir, 'output/stage1_mapping_overview.png');
const manifest = JSON.parse(await fs.readFile(path.join(datasetDir, 'manifest.json'), 'utf8'));

function assertOpenLicense(license) {
  if (!/\bCC0\b|\bCC BY(?:-SA)?(?:\s|$)/i.test(String(license || ''))) {
    throw new Error(`Dataset contains a photo without a recognized CC0/CC BY license`);
  }
}

function percentile(values, p) {
  const sorted = [...values].sort((a, b) => a - b);
  const position = (sorted.length - 1) * p;
  const lower = Math.floor(position);
  const upper = Math.ceil(position);
  return sorted[lower] + (sorted[upper] - sorted[lower]) * (position - lower);
}

const subjects = [];
for (const person of manifest.people) {
  assertOpenLicense(person.license);
  if (!['male', 'female'].includes(person.expectedGenderPresentation)) {
    throw new Error(`Missing user-selected mannequin model for ${person.id}`);
  }
  const photoPath = path.join(peopleDir, person.filename);
  const photoBuffer = await fs.readFile(photoPath);
  const sha256 = createHash('sha256').update(photoBuffer).digest('hex');
  if (sha256 !== person.sha256) {
    photoBuffer.fill(0);
    throw new Error(`Dataset checksum mismatch for ${person.id}`);
  }

  let result;
  const started = Date.now();
  try {
    result = await deriveBodySpec3D({
      photoBase64: photoBuffer,
      genderModel: person.expectedGenderPresentation,
    });
  } finally {
    photoBuffer.fill(0);
  }
  const elapsedMs = Date.now() - started;
  const bodySpec = result.bodySpec;
  const mannequinPath = path.join(bankDir, bodySpec.mannequinBucketId, 'front_rgb.png');
  await fs.access(mannequinPath);
  subjects.push({
    id: person.id,
    photoPath,
    mannequinPath,
    bucketId: bodySpec.mannequinBucketId,
    bodyType: bodySpec.bodyType,
    expectedBodyType: person.expectedBodyType,
    framing: bodySpec.framing,
    expectedFraming: person.expectedFraming,
    overallConfidence: bodySpec.confidence.overall,
    lowerBodyConfidence: bodySpec.confidence.lowerBody,
    shoulderToHip: bodySpec.ratios.shoulderToHip,
    waistToHip: bodySpec.ratios.waistToHip,
    torsoToLeg: bodySpec.ratios.torsoToLeg,
    relativeMassIndex: bodySpec.ratios.relativeMassIndex,
    elapsedMs,
  });
}

const python = process.env.STAGE1_PYTHON || path.join(repoRoot, 'backend/mannequin-stage1/.venv/bin/python');
const contact = spawnSync(
  python,
  [path.join(repoRoot, 'backend/mannequin-stage1/create_contact_sheet.py')],
  {
    input: JSON.stringify({ subjects, outputPath }),
    encoding: 'utf8',
    maxBuffer: 8 * 1024 * 1024,
  }
);
if (contact.error || contact.status !== 0) {
  throw new Error('Failed to create the local Stage 1 contact sheet');
}

const latencies = subjects.map((subject) => subject.elapsedMs);
const bodyTypeMatchCount = subjects.filter(({ bodyType, expectedBodyType }) =>
  bodyType === expectedBodyType,
).length;
const framingMatchCount = subjects.filter(({ framing, expectedFraming }) =>
  framing === expectedFraming,
).length;
console.log(JSON.stringify({
  subjectCount: subjects.length,
  contactSheet: path.relative(repoRoot, outputPath),
  bodyTypeMatchCount,
  framingMatchCount,
  latencyMs: { p50: Math.round(percentile(latencies, 0.5)), p95: Math.round(percentile(latencies, 0.95)) },
  assignments: subjects.map(({ id, bucketId, bodyType, expectedBodyType, framing, expectedFraming, overallConfidence, lowerBodyConfidence, elapsedMs }) =>
    ({ id, bucketId, bodyType, expectedBodyType, framing, expectedFraming, overallConfidence, lowerBodyConfidence, elapsedMs })),
}, null, 2));
