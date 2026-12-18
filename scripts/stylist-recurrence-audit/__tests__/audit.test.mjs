import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';

const execFileAsync = promisify(execFile);

import {
  detectImageExt,
  extractItemsFromPayload,
  normalizeSlot,
  safeSlug,
  sanitizePayload,
} from '../fetch_completed_result.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const FETCH_SCRIPT = path.resolve(__dirname, '..', 'fetch_completed_result.mjs');
const ANALYZE_SCRIPT = path.resolve(__dirname, '..', 'analyze_recurrence.py');

test('safeSlug normalizes text and handles empty input', () => {
  assert.equal(safeSlug('Linen Blazer — Navy!'), 'linen_blazer_navy');
  assert.equal(safeSlug('Crème Brûlée Coat', 12), 'creme_brulee');
  assert.equal(safeSlug('   ---   '), 'item');
  assert.equal(safeSlug(''), 'item');
});

test('detectImageExt detects magic bytes and falls back to content-type', () => {
  assert.equal(detectImageExt('application/octet-stream', Buffer.from([0xff, 0xd8, 0xff, 0xe0, 0, 0, 0, 0, 0, 0, 0, 0])), 'jpg');
  assert.equal(detectImageExt('application/octet-stream', Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 0])), 'png');
  assert.equal(detectImageExt('application/octet-stream', Buffer.from('RIFF1234WEBP', 'ascii')), 'webp');
  assert.equal(detectImageExt('image/png; charset=utf-8', Buffer.from('not-magic')), 'png');
  assert.equal(detectImageExt('image/webp', Buffer.from('not-magic')), 'webp');
  assert.equal(detectImageExt('', Buffer.from('not-magic')), 'jpg');
});

test('normalizeSlot maps aliases to canonical slots', () => {
  assert.equal(normalizeSlot('layer'), 'outerwear');
  assert.equal(normalizeSlot('Jacket'), 'outerwear');
  assert.equal(normalizeSlot('trousers'), 'bottom');
  assert.equal(normalizeSlot('footwear'), 'shoes');
  assert.equal(normalizeSlot('shirt'), 'top');
});

test('sanitizePayload strips sensitive keys recursively', () => {
  const input = {
    user_id: 'secret-user',
    access_token: 'tok-123',
    nested: { api_key: 'k', ok: 'keep' },
    outfits: [{ id: 'o1', userId: 'u2', items: [{ id: 'i1' }] }],
  };
  const out = sanitizePayload(input);
  assert.equal('user_id' in out, false);
  assert.equal('access_token' in out, false);
  assert.equal('api_key' in out.nested, false);
  assert.equal(out.nested.ok, 'keep');
  assert.equal('userId' in out.outfits[0], false);
  assert.equal(out.outfits[0].items[0].id, 'i1');
});

test('extractItemsFromPayload extracts outfits, items, image fallback, and diagnostics', () => {
  const payload = {
    engineVersion: 'stylist6-v3',
    visualStatus: 'applied',
    diagnostics: {
      composerModel: 'gemini-2.5-flash',
      editorModel: 'nemotron',
      latencyMs: 4200,
      showroomSlotCounts: { top: 8, bottom: 8 },
      showroomRenderedCount: 24,
      visualAtelierStatus: 'ok',
      editorScores: [9.1, 8.7],
    },
    outfits: [
      {
        id: 'look-a',
        direction: 'Quiet Luxury',
        items: [
          { id: 'sku-1', slot: 'shirt', name: 'Silk Shirt', brand: 'Toteme', price: 320, currency: 'USD', imageUrl: 'https://img/1.jpg', shopUrl: 'https://shop/1' },
          { id: 'sku-2', slot: 'layer', name: 'Wool Coat', brand: 'COS', price: 250, currency: 'USD', image: 'https://img/2.png' },
          { id: 'sku-3', slot: 'trousers', name: 'Pleated Pants', brand: 'Zara' },
          { id: 'sku-4', slot: 'footwear', name: 'Loafers', brand: 'Massimo' },
          { id: 'sku-5-ignored', slot: 'accessory', name: 'Belt' },
        ],
      },
    ],
  };

  const rows = extractItemsFromPayload(payload, {
    runId: 'run01',
    group: 'A',
    style: 'classic',
    occasion: 'work',
    comment: 'test',
    requestId: 'req-1',
    createdAt: '2026-12-18T10:00:00Z',
  });

  assert.equal(rows.length, 4);
  assert.equal(rows[0].slot, 'top');
  assert.equal(rows[0].image_url, 'https://img/1.jpg');
  assert.equal(rows[1].slot, 'outerwear');
  assert.equal(rows[1].image_url, 'https://img/2.png');
  assert.equal(rows[2].slot, 'bottom');
  assert.equal(rows[3].slot, 'shoes');
  assert.equal(rows[0].diagnostics.composerModel, 'gemini-2.5-flash');
  assert.equal(rows[0].engineVersion, 'stylist6-v3');
});

test('extractItemsFromPayload maps macroCategory and type when slot/category are absent', () => {
  const payload = {
    outfits: [
      {
        id: 'look-macro',
        items: [
          { id: 'm1', macroCategory: 'top', name: 'Polo' },
          { id: 'm2', macroCategory: 'outerwear', name: 'Blazer' },
          { id: 'm3', type: 'trousers', name: 'Chinos' },
          { id: 'm4', type: 'shoes', name: 'Derbies' },
        ],
      },
    ],
  };
  const rows = extractItemsFromPayload(payload, { runId: 'r-macro' });
  assert.deepEqual(
    rows.map((r) => r.slot),
    ['top', 'outerwear', 'bottom', 'shoes'],
  );
});

test('fetch_completed_result.mjs + analyze_recurrence.py end-to-end on synthetic fixture', async (t) => {
  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'stylist-audit-test-'));
  t.after(() => fs.rmSync(tmpRoot, { recursive: true, force: true }));

  const imgDir = path.join(tmpRoot, 'server_imgs');
  fs.mkdirSync(imgDir, { recursive: true });

  // Generate 4 distinct valid JPEG images using Pillow
  await execFileAsync('python3', [
    '-c',
    `
from PIL import Image, ImageDraw
import sys
out = sys.argv[1]
specs = [
  ('img1.jpg', (30, 80, 160), (240, 200, 60)),
  ('img2.jpg', (180, 50, 60), (255, 255, 255)),
  ('img3.jpg', (40, 140, 90), (20, 30, 40)),
  ('img4.jpg', (120, 90, 170), (220, 220, 220)),
]
for name, bg, fg in specs:
  im = Image.new('RGB', (120, 120), bg)
  d = ImageDraw.Draw(im)
  d.rectangle([20, 20, 100, 100], fill=fg)
  im.save(f"{out}/{name}", format='JPEG', quality=92)
`,
    imgDir,
  ]);

  const img1Bytes = fs.readFileSync(path.join(imgDir, 'img1.jpg'));
  const img2Bytes = fs.readFileSync(path.join(imgDir, 'img2.jpg'));
  const img3Bytes = fs.readFileSync(path.join(imgDir, 'img3.jpg'));
  const img4Bytes = fs.readFileSync(path.join(imgDir, 'img4.jpg'));

  let serverRows = [];
  const server = http.createServer((req, res) => {
    if (req.url?.startsWith('/rest/v1/stylist6_completed_results')) {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify(serverRows));
      return;
    }
    const map = {
      '/img/1.jpg': img1Bytes,
      '/img/1_mirror.jpg': img1Bytes, // different URL, byte-identical!
      '/img/2.jpg': img2Bytes,
      '/img/3.jpg': img3Bytes,
      '/img/4.jpg': img4Bytes,
    };
    const body = map[req.url];
    if (body) {
      res.writeHead(200, { 'Content-Type': 'image/jpeg' });
      res.end(body);
      return;
    }
    res.writeHead(404);
    res.end('Not found');
  });

  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  t.after(() => {
    server.closeAllConnections?.();
    server.close();
  });
  const { port } = server.address();
  const baseUrl = `http://127.0.0.1:${port}`;

  const envFile = path.join(tmpRoot, '.env.test');
  fs.writeFileSync(envFile, `EXPO_PUBLIC_SUPABASE_URL=${baseUrl}\nSUPABASE_SERVICE_KEY=test-service-key\n`);

  const archiveDir = path.join(tmpRoot, 'archive');
  const artifactDir = path.join(tmpRoot, 'artifacts');

  const runs = [
    {
      runId: 'run01',
      group: 'A',
      style: 'classic',
      occasion: 'work',
      request_id: 'req-01',
      items: [
        { id: 'sku-a1', slot: 'top', name: 'White Shirt', brand: 'COS', imageUrl: `${baseUrl}/img/1.jpg` },
        { id: 'sku-a2', slot: 'outerwear', name: 'Navy Blazer', brand: 'Massimo', imageUrl: `${baseUrl}/img/2.jpg` },
        { id: 'sku-a3', slot: 'bottom', name: 'Grey Trousers', brand: 'Zara', imageUrl: `${baseUrl}/img/3.jpg` },
        { id: 'sku-a4', slot: 'shoes', name: 'Black Loafers', brand: 'Tod', imageUrl: `${baseUrl}/img/4.jpg` },
      ],
    },
    {
      runId: 'run02',
      group: 'A',
      style: 'classic',
      occasion: 'work',
      request_id: 'req-02',
      items: [
        // cross-SKU identical URL (sku-b1 uses /img/2.jpg), plus within-deck repeat of sku-b1
        { id: 'sku-b1', slot: 'top', name: 'Cream Tee', brand: 'Uniqlo', imageUrl: `${baseUrl}/img/2.jpg` },
        { id: 'sku-b1', slot: 'outerwear', name: 'Cream Tee Dup', brand: 'Uniqlo', imageUrl: `${baseUrl}/img/2.jpg` },
        { id: 'sku-b3', slot: 'bottom', name: 'Chinos', brand: 'Gant', imageUrl: `${baseUrl}/img/3.jpg` },
        { id: 'sku-b4', slot: 'shoes', name: 'Derbies', brand: 'Aurelien', imageUrl: `${baseUrl}/img/4.jpg` },
      ],
    },
    {
      runId: 'run03',
      group: 'A',
      style: 'classic',
      occasion: 'work',
      request_id: 'req-03',
      items: [
        // Lag-2 repeat of sku-a1 with different URL (/img/1_mirror.jpg) but identical bytes
        { id: 'sku-a1', slot: 'top', name: 'White Shirt', brand: 'COS', imageUrl: `${baseUrl}/img/1_mirror.jpg` },
        { id: 'sku-c2', slot: 'outerwear', name: 'Trench', brand: 'Arket', imageUrl: `${baseUrl}/img/2.jpg` },
        { id: 'sku-c3', slot: 'bottom', name: 'Slacks', brand: 'COS', imageUrl: `${baseUrl}/img/3.jpg` },
        { id: 'sku-c4', slot: 'shoes', name: 'Boots', brand: 'Zara', imageUrl: `${baseUrl}/img/4.jpg` },
      ],
    },
    {
      runId: 'run08',
      group: 'C',
      style: 'casual',
      occasion: 'casual',
      request_id: 'req-08',
      items: [
        { id: 'sku-a1', slot: 'top', name: 'White Shirt', brand: 'COS', imageUrl: `${baseUrl}/img/1.jpg` },
        { id: 'sku-d2', slot: 'shoes', name: 'Sneakers', brand: 'Common', imageUrl: `${baseUrl}/img/4.jpg` },
      ],
    },
  ];

  for (const r of runs) {
    serverRows = [
      {
        request_id: r.request_id,
        created_at: '2026-12-18T12:00:00Z',
        response_payload: {
          success: true,
          generationRequestId: r.request_id,
          user_id: 'should-be-stripped',
          engineVersion: 'stylist6-v3',
          outfits: [{ id: `${r.runId}-look1`, direction: 'Test Look', items: r.items }],
        },
      },
      ...serverRows,
    ];

    await execFileAsync('node', [
      FETCH_SCRIPT,
      '--run-id', r.runId,
      '--group', r.group,
      '--style', r.style,
      '--occasion', r.occasion,
      '--comment', '',
      '--since', '2026-12-18T00:00:00Z',
      '--out', archiveDir,
      '--env-file', envFile,
    ]);
  }

  // Verify fetch outputs
  const captured = JSON.parse(fs.readFileSync(path.join(archiveDir, 'captured_request_ids.json'), 'utf8'));
  assert.deepEqual(captured, ['req-01', 'req-02', 'req-03', 'req-08']);
  const raw01 = JSON.parse(fs.readFileSync(path.join(archiveDir, 'raw_responses', 'run01_req_01.json'), 'utf8'));
  assert.equal('user_id' in raw01.response_payload, false);

  // Run analyze_recurrence.py
  await execFileAsync('python3', [
    ANALYZE_SCRIPT,
    '--archive', archiveDir,
    '--artifact-dir', artifactDir,
  ]);

  const summary = JSON.parse(fs.readFileSync(path.join(archiveDir, 'analysis_summary.json'), 'utf8'));
  assert.equal(summary.totals.total_runs, 4);
  assert.equal(summary.totals.total_slots, 14);
  assert.equal(summary.totals.downloaded_images, 14);
  assert.equal(summary.totals.unique_image_sha256, 4);
  assert.equal(summary.different_urls_identical_bytes.length, 1);
  assert.equal(summary.cross_sku_identical_image_urls.length, 3);
  assert.equal(summary.within_deck_repetition.length, 1);
  assert.equal(summary.within_deck_repetition[0].run_id, 'run02');
  assert.equal(summary.lag_analysis.group_a.summary.lag_2.pairs, 1);
  assert.equal(summary.lag_analysis.group_a.summary.lag_2.avg_sku_overlap, 1);
  assert.ok(summary.cross_style_occasion_overlap.length >= 1);

  const img1Sha = createHash('sha256').update(img1Bytes).digest('hex');
  const img1Entry = summary.frequency_table.find((e) => e.image_sha256 === img1Sha);
  assert.equal(img1Entry.count, 3);

  assert.ok(fs.existsSync(path.join(archiveDir, 'generated_items.csv')));
  assert.ok(fs.existsSync(path.join(archiveDir, 'contact_sheets', 'recurring_images_sheet.jpg')));
  assert.ok(fs.existsSync(path.join(archiveDir, 'contact_sheets', 'all_runs_master_sheet.jpg')));
  assert.ok(fs.existsSync(path.join(artifactDir, 'recurring_images_sheet.jpg')));
  assert.ok(fs.existsSync(path.join(artifactDir, 'all_runs_master_sheet.jpg')));
  assert.ok(fs.readdirSync(path.join(archiveDir, 'clothing_images', 'unique_by_hash')).length === 4);
});
