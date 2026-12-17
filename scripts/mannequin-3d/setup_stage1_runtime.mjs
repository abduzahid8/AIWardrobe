#!/usr/bin/env node

import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const stageDir = path.join(repoRoot, 'backend/mannequin-stage1');
const venvDir = path.join(stageDir, '.venv');
const python = path.join(venvDir, 'bin/python');
const modelDir = path.join(stageDir, 'models');
const modelPath = path.join(modelDir, 'pose_landmarker_heavy.task');
const modelUrl = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task';
const expectedSha256 = '64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b';

try {
  execFileSync('python3.11', ['--version'], { stdio: 'ignore' });
} catch {
  throw new Error('Python 3.11 is required to set up the Stage 1 CPU runtime');
}

await fs.mkdir(stageDir, { recursive: true });
try {
  await fs.access(python);
} catch {
  execFileSync('python3.11', ['-m', 'venv', venvDir], { stdio: 'inherit' });
}
execFileSync(python, ['-m', 'pip', 'install', '--no-deps', '-r', path.join(stageDir, 'requirements.txt')], { stdio: 'inherit' });

await fs.mkdir(modelDir, { recursive: true });
let modelBytes;
try {
  modelBytes = await fs.readFile(modelPath);
} catch {
  const response = await fetch(modelUrl);
  if (!response.ok) throw new Error(`MediaPipe model download failed with HTTP ${response.status}`);
  modelBytes = Buffer.from(await response.arrayBuffer());
}
const sha256 = createHash('sha256').update(modelBytes).digest('hex');
if (sha256 !== expectedSha256) throw new Error(`MediaPipe model SHA-256 mismatch: ${sha256}`);
await fs.writeFile(modelPath, modelBytes, { mode: 0o600 });
console.log('Stage 1 CPU runtime and checksum-verified MediaPipe model are ready.');
