/** @jest-environment node */
const { readFileSync } = require('node:fs');
const { resolve } = require('node:path');
const ts = require('typescript');

const source = readFileSync(
  resolve(__dirname, '../../backend/supabase/functions/mannequin-tryon/index.ts'),
  'utf8'
);
const compiled = ts.transpileModule(source, {
  compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS },
}).outputText;

// Exercise the real Edge handler with only its Deno host and network ports replaced.
function setup(denied) {
  let handle;
  const enforceRateLimit = jest.fn(async () => denied);
  const upstream = jest.fn(async () => Response.json({ code: 'DAILY_QUOTA_EXCEEDED' }, { status: 429 }));
  const imports = (name) =>
    name.endsWith('/server.ts')
      ? {
          serve: (fn) => {
            handle = fn;
          },
        }
      : { enforceRateLimit };
  const deno = {
    env: { get: (key) => (key === 'RENDER_API_URL' ? 'https://api.example.test/' : undefined) },
  };
  new Function('require', 'exports', 'Deno', 'fetch', compiled)(imports, {}, deno, upstream);
  return { enforceRateLimit, upstream, handle };
}
function request(action) {
  return new Request('https://project.example.test/functions/v1/mannequin-tryon', {
    method: 'POST',
    headers: { authorization: 'Bearer fixture', 'idempotency-key': 'one-request' },
    body: JSON.stringify({ action, mannequinBucketId: 'f_h1_sh1_wt1_b1' }),
  });
}
test.each([
  ['resolve', '/api/mannequin/resolve', false],
  ['derive', '/api/mannequin/derive', true],
  ['legacy', '/try-on', true],
  ['render', '/api/tryon/render', true],
])(
  'Edge %s forwards the caller, metering choice, request ID and upstream status once',
  async (action, path, meterPaidWork) => {
    const { handle, upstream, enforceRateLimit } = setup(null);
    const input = request(action);
    const response = await handle(input);
    expect(enforceRateLimit).toHaveBeenCalledWith(
      input,
      expect.objectContaining({
        feature: meterPaidWork ? 'try-on' : 'mannequin-resolve',
        meterPaidWork,
      })
    );
    expect(upstream).toHaveBeenCalledTimes(1);
    const [url, options] = upstream.mock.calls[0];
    expect(url).toBe('https://api.example.test' + path);
    expect(options.headers).toMatchObject({
      Authorization: 'Bearer fixture',
      'Idempotency-Key': 'one-request',
    });
    expect(JSON.parse(options.body)).toEqual({ mannequinBucketId: 'f_h1_sh1_wt1_b1' });
    expect(response.status).toBe(429);
    expect(await response.json()).toEqual({ code: 'DAILY_QUOTA_EXCEEDED' });
  }
);

test('Edge auth and quota denial prevent all proxy work', async () => {
  for (const status of [401, 403, 429]) {
    const { handle, upstream } = setup(new Response(null, { status }));
    expect((await handle(request('render'))).status).toBe(status);
    expect(upstream).not.toHaveBeenCalled();
  }
});
