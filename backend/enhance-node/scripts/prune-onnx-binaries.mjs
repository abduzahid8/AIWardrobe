import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

/**
 * On Linux x64 builds (Vercel), recursively removes non-linux/x64 native binaries
 * under node_modules/onnxruntime-node/bin/ so the unzipped bundle stays ~68 MB.
 */
export async function pruneOnnxBinaries(
  rootDir = process.cwd(),
  platform = process.platform,
  arch = process.arch,
) {
  if (platform !== 'linux' || arch !== 'x64') {
    return { pruned: [] };
  }

  const binRoot = path.join(rootDir, 'node_modules', 'onnxruntime-node', 'bin');
  if (!fs.existsSync(binRoot)) {
    return { pruned: [] };
  }

  const pruned = [];
  const napiDirs = await fs.promises.readdir(binRoot, { withFileTypes: true });
  for (const napiEntry of napiDirs) {
    if (!napiEntry.isDirectory()) continue;
    const napiPath = path.join(binRoot, napiEntry.name);
    const platEntries = await fs.promises.readdir(napiPath, { withFileTypes: true });
    for (const plat of platEntries) {
      if (!plat.isDirectory()) continue;
      const platPath = path.join(napiPath, plat.name);
      if (plat.name !== 'linux') {
        await fs.promises.rm(platPath, { recursive: true, force: true });
        pruned.push(`${napiEntry.name}/${plat.name}`);
        continue;
      }
      const archEntries = await fs.promises.readdir(platPath, { withFileTypes: true });
      for (const a of archEntries) {
        if (a.name !== 'x64') {
          await fs.promises.rm(path.join(platPath, a.name), { recursive: true, force: true });
          pruned.push(`${napiEntry.name}/linux/${a.name}`);
        }
      }
    }
  }

  return { pruned };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const result = await pruneOnnxBinaries();
  console.log('[prune-onnx-binaries]', JSON.stringify(result));
}
