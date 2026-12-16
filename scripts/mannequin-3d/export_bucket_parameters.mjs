#!/usr/bin/env node

import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(scriptDir, '../..');
const sourcePath = path.join(scriptDir, 'output/bank/manifest.json');
const outputPath = path.join(repoRoot, 'backend/mannequin-stage1/bucket_parameters.json');

const manifest = JSON.parse(await fs.readFile(sourcePath, 'utf8'));
if (manifest.schemaVersion !== 'mannequin-bank/v1' || manifest.complete !== true) {
  throw new Error('Expected a complete mannequin-bank/v1 manifest');
}
if (manifest.totalCanonicalBuckets !== 216 || manifest.buckets?.length !== 216) {
  throw new Error(`Expected 216 canonical buckets, got ${manifest.buckets?.length ?? 0}`);
}

const seen = new Set();
const buckets = manifest.buckets.map((bucket) => {
  const { id, gender, deform, bounds } = bucket;
  if (!id || seen.has(id)) throw new Error(`Missing or duplicate bucket id: ${id}`);
  if (!['male', 'female'].includes(gender)) throw new Error(`Invalid gender model for ${id}`);
  if (!deform || !Number.isFinite(deform.heightScale) || !bounds || !Number.isFinite(bounds.height)) {
    throw new Error(`Incomplete deformation parameters for ${id}`);
  }
  seen.add(id);
  return { id, gender, deform, bounds };
});

await fs.mkdir(path.dirname(outputPath), { recursive: true });
await fs.writeFile(outputPath, `${JSON.stringify({
  schemaVersion: 'mannequin-bucket-parameters/v1',
  sourceSchemaVersion: manifest.schemaVersion,
  sourceGeneratedAt: manifest.generatedAt,
  bucketCount: buckets.length,
  buckets,
}, null, 2)}\n`);
console.log(`Exported ${buckets.length} bucket parameter records to ${path.relative(repoRoot, outputPath)}`);
