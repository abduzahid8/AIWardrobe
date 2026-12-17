// Non-interactive deployment of the isolated try-on Worker. Never pass secret values via argv.
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

process.chdir(fileURLToPath(new URL('.', import.meta.url)));
const required = (name) => {
  if (!process.env[name]) throw new Error('Missing ' + name);
  return process.env[name];
};
const credentials = {
  SUPABASE_URL: required('EXPO_PUBLIC_SUPABASE_URL'),
  SUPABASE_ANON_KEY: required('EXPO_PUBLIC_SUPABASE_ANON_KEY'),
  MODAL_SHARED_SECRET: required('MODAL_SHARED_SECRET'),
  API_PROXY_SHARED_SECRET: required('API_PROXY_SHARED_SECRET'),
};
if (
  !/^https:\/\/[a-z0-9-]+\.supabase\.co\/?$/.test(credentials.SUPABASE_URL) ||
  credentials.SUPABASE_ANON_KEY.startsWith('sb_secret_')
)
  throw new Error('Check Supabase public settings');
const sha = execFileSync('git', ['rev-parse', 'HEAD'], { encoding: 'utf8' }).trim();
const env = {
  PATH: process.env.PATH,
  HOME: process.env.HOME,
  CI: 'true',
  WRANGLER_HIDE_BANNER: 'true',
  WRANGLER_SEND_METRICS: 'false',
  BROWSER: '/usr/bin/false',
  CLOUDFLARE_API_TOKEN: required('CLOUDFLARE_API_TOKEN'),
  CLOUDFLARE_ACCOUNT_ID: required('CLOUDFLARE_ACCOUNT_ID'),
};
const wrangler = (...args) =>
  execFileSync(process.execPath, ['node_modules/wrangler/bin/wrangler.js', ...args], {
    stdio: 'inherit',
    env,
  });
const basics = JSON.parse(readFileSync('src/basics.json', 'utf8'));
const directory = mkdtempSync(join(tmpdir(), 'aiw-deploy-'));
try {
  const secrets = join(directory, 'bindings.json');
  writeFileSync(secrets, JSON.stringify(credentials), { mode: 0o600 });
  wrangler('deploy', '--dry-run', '--secrets-file', secrets);
  if (!process.argv.includes('--worker-only')) {
    wrangler('d1', 'migrations', 'apply', 'aiwardrobe-tryon-quota', '--remote');
    for (const [id, { sha256 }] of Object.entries(basics)) {
      const file = '../../assets/images/' + id + '.png';
      if (createHash('sha256').update(readFileSync(file)).digest('hex') !== sha256)
        throw new Error('Unexpected asset ' + id);
      wrangler(
        'r2',
        'object',
        'put',
        'aiwardrobe-mannequin-v2/catalog-tryon/basics/v1/' + id + '.png',
        '--file',
        file,
        '--content-type',
        'image/png',
        '--remote'
      );
    }
  }
  wrangler('deploy', '--message', 'AIWardrobe try-on ' + sha, '--secrets-file', secrets);
} finally {
  rmSync(directory, { recursive: true, force: true });
}
