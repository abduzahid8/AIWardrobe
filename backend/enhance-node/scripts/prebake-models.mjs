import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

export const PREBAKE_MODELS = [
  {
    name: 'rmbg',
    filename: 'model_quantized.onnx',
    url: 'https://huggingface.co/briaai/RMBG-1.4/resolve/main/onnx/model_quantized.onnx',
    minBytes: 35_000_000,
  },
  {
    name: 'segformer',
    filename: 'segformer_clothes_q8.onnx',
    url: 'https://huggingface.co/Xenova/segformer_b2_clothes/resolve/main/onnx/model_quantized.onnx',
    minBytes: 20_000_000,
  },
];

const DOWNLOAD_TIMEOUT_MS = 60_000;

/**
 * Downloads quantized ONNX weights into `models/` during Linux/Vercel builds so
 * cold starts avoid runtime HuggingFace fetches. Non-fatal when offline unless
 * ENHANCE_PREBAKE_REQUIRED === '1'.
 */
export async function prebakeModels({
  rootDir = process.cwd(),
  platform = process.platform,
  arch = process.arch,
  env = process.env,
  fetcher = fetch,
} = {}) {
  if (env.ENHANCE_PREBAKE_MODELS === '0') {
    return { skipped: 'disabled', downloaded: [], cached: [], failed: [] };
  }

  const isVercelOrLinux =
    Boolean(env.VERCEL) || (platform === 'linux' && arch === 'x64') || env.ENHANCE_PREBAKE_FORCE === '1';
  if (!isVercelOrLinux) {
    return { skipped: `non_linux_${platform}_${arch}`, downloaded: [], cached: [], failed: [] };
  }

  const required = env.ENHANCE_PREBAKE_REQUIRED === '1';
  const modelsDir = path.join(rootDir, 'models');
  await fs.promises.mkdir(modelsDir, { recursive: true });

  const downloaded = [];
  const cached = [];
  const failed = [];

  for (const model of PREBAKE_MODELS) {
    const target = path.join(modelsDir, model.filename);
    try {
      const stat = await fs.promises.stat(target);
      if (stat.isFile() && stat.size >= model.minBytes) {
        cached.push(model.filename);
        continue;
      }
    } catch {
      // Not present yet.
    }

    const tmpPath = `${target}.tmp-${process.pid}-${Date.now()}`;
    try {
      const response = await fetcher(model.url, {
        redirect: 'follow',
        signal: AbortSignal.timeout(DOWNLOAD_TIMEOUT_MS),
      });
      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`);
      }
      const bytes = Buffer.from(await response.arrayBuffer());
      if (bytes.length < model.minBytes) {
        throw new Error(`Downloaded size ${bytes.length} < minBytes ${model.minBytes}`);
      }
      await fs.promises.writeFile(tmpPath, bytes);
      await fs.promises.rename(tmpPath, target);
      downloaded.push({ filename: model.filename, bytes: bytes.length });
    } catch (err) {
      await fs.promises.rm(tmpPath, { force: true }).catch(() => undefined);
      const message = err instanceof Error ? err.message : String(err);
      failed.push({ filename: model.filename, error: message });
      if (required) {
        throw new Error(`Failed to prebake ${model.filename}: ${message}`);
      }
      console.warn(`[prebake-models] Warning: skipping ${model.filename} (${message})`);
    }
  }

  return { skipped: null, downloaded, cached, failed };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const result = await prebakeModels();
  console.log('[prebake-models]', JSON.stringify(result));
}
