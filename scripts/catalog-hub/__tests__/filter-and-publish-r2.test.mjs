import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import sharp from 'sharp';
import {
  parseCliArgs,
  buildContactSheet,
  runFilterAndPublish,
} from '../filter-and-publish-r2.mjs';

async function makeCleanStudioJpeg() {
  const overlay = await sharp({
    create: { width: 90, height: 110, channels: 3, background: { r: 40, g: 50, b: 60 } },
  })
    .png()
    .toBuffer();

  return sharp({
    create: { width: 220, height: 220, channels: 3, background: { r: 250, g: 250, b: 250 } },
  })
    .composite([{ input: overlay, left: 65, top: 55 }])
    .jpeg({ quality: 90 })
    .toBuffer();
}

test('parseCliArgs defaults to dry-run and lets explicit --dry-run override --upload-r2 and --apply-supabase', () => {
  const def = parseCliArgs([]);
  assert.equal(def.dryRun, true);
  assert.equal(def.uploadR2, false);
  assert.equal(def.applySupabase, false);

  const upload = parseCliArgs(['--upload-r2', '--apply-supabase', '--max-items', '25', '--contact-sheet']);
  assert.equal(upload.dryRun, false);
  assert.equal(upload.uploadR2, true);
  assert.equal(upload.applySupabase, true);
  assert.equal(upload.maxItems, 25);
  assert.equal(upload.contactSheet, true);

  const overridden = parseCliArgs(['--upload-r2', '--apply-supabase', '--dry-run']);
  assert.equal(overridden.dryRun, true);
  assert.equal(overridden.uploadR2, false);
  assert.equal(overridden.applySupabase, false);
});

test('runFilterAndPublish supports --dry-run, idempotent --upload-r2 skip via HEAD, and mocked --apply-supabase with product-only provenance', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'r2-filter-publish-test-'));
  try {
    const cleanBuf = await makeCleanStudioJpeg();
    const catalogPath = path.join(tmpDir, 'catalog.json');
    const outDry = path.join(tmpDir, 'out-dry');
    const outLive = path.join(tmpDir, 'out-live');

    fs.writeFileSync(
      catalogPath,
      JSON.stringify([
        {
          id: 'cos-tee-1',
          brand: 'COS',
          name: 'Heavyweight Cotton Tee',
          price: 45,
          currency: 'USD',
          category: 'tops',
          garment_type: 'upper_body',
          gender: 'menswear',
          description: 'Clean studio cotton tee',
          image_url: 'https://cdn.example.com/cos-tee-1.jpg',
          source: 'cos-official',
          source_url: 'https://www.cos.com/en/tee-1',
          external_id: 'COS-1',
        },
        {
          id: 'cos-coat-2',
          brand: 'COS',
          name: 'Structured Wool Overcoat',
          price: 290,
          currency: 'USD',
          category: 'outerwear',
          garment_type: 'upper_body',
          gender: 'menswear',
          description: 'Tailored wool coat',
          image_url: 'https://cdn.example.com/cos-coat-2.jpg',
          source: 'cos-official',
          source_url: 'https://www.cos.com/en/coat-2',
          external_id: 'COS-2',
        },
      ])
    );

    const mockR2Config = {
      configured: true,
      endpoint: 'https://acc.r2.cloudflarestorage.com',
      bucket: 'aiwardrobe-catalog',
      accessKeyId: 'AKIA',
      secretAccessKey: 'SECRET',
      publicUrl: 'https://pub-3193c5f006904d36bbc20db7b8cc8a8b.r2.dev',
    };

    const mockVision = {
      visionResult: {
        faceCount: 0,
        maxFaceConfidence: 0,
        humanCount: 0,
        maxHumanConfidence: 0,
        poseCount: 0,
        poseKeypointsCount: 0,
        error: null,
      },
    };

    // 1. Dry-run: generates report + contact sheet without calling R2 or Supabase
    let dryR2Calls = 0;
    const { report: dryReport } = await runFilterAndPublish({
      catalogJson: [catalogPath],
      maxItems: 10,
      outDir: outDry,
      contactSheet: true,
      dryRun: true,
      r2Config: mockR2Config,
      r2Fetch: async () => {
        dryR2Calls += 1;
        return new Response('', { status: 200 });
      },
      fetch: async () => new Response(cleanBuf, { status: 200 }),
      visionOptions: mockVision,
    });
    assert.equal(dryReport.dryRun, true);
    assert.equal(dryReport.passedCount, 2);
    assert.equal(dryReport.r2Uploaded, 0);
    assert.equal(dryR2Calls, 0);
    assert.ok(fs.existsSync(path.join(outDry, 'filter_report.json')));
    assert.ok(fs.existsSync(path.join(outDry, 'qa_passed_sheet.jpg')));

    // 2. Live --upload-r2 + --apply-supabase: first item skips existing via HEAD 200, second PUTs after HEAD 404
    const r2Methods = [];
    const upsertedBatches = [];
    let headCall = 0;

    const mockSupabase = {
      from(table) {
        assert.equal(table, 'shop_catalog');
        return {
          async upsert(batch, opts) {
            upsertedBatches.push({ batch, opts });
            return { error: null };
          },
        };
      },
    };

    const { report: liveReport } = await runFilterAndPublish({
      catalogJson: [catalogPath],
      maxItems: 10,
      concurrency: 1,
      outDir: outLive,
      uploadR2: true,
      applySupabase: true,
      dryRun: false,
      r2Config: mockR2Config,
      r2Fetch: async (_url, init) => {
        r2Methods.push(init.method);
        if (init.method === 'HEAD') {
          headCall += 1;
          if (headCall === 1) {
            return new Response('', { status: 200, headers: { etag: '"existing"', 'content-length': '1234' } });
          }
          return new Response('', { status: 404 });
        }
        return new Response('', { status: 200 });
      },
      supabaseClient: mockSupabase,
      fetch: async () => new Response(cleanBuf, { status: 200 }),
      visionOptions: mockVision,
    });

    assert.equal(liveReport.dryRun, false);
    assert.equal(liveReport.passedCount, 2);
    assert.equal(liveReport.r2SkippedExisting, 1);
    assert.equal(liveReport.r2Uploaded, 1);
    assert.equal(liveReport.supabaseUpserted, 2);
    assert.deepEqual(r2Methods, ['HEAD', 'HEAD', 'PUT']);
    assert.equal(upsertedBatches.length, 1);

    const rows = upsertedBatches[0].batch;
    assert.equal(rows.length, 2);
    for (const row of rows) {
      assert.equal(Object.keys(row).length, 17);
      assert.ok(row.image_url.startsWith('https://pub-3193c5f006904d36bbc20db7b8cc8a8b.r2.dev/'));
      assert.ok(row.source.endsWith('-r2-product-only-no-model'));
      assert.match(row.description, /product-only/i);
      assert.match(row.description, /clean background/i);
    }

    // Direct contact sheet helper check
    const sheetPath = path.join(tmpDir, 'manual_sheet.jpg');
    const sheet = await buildContactSheet([{ buffer: cleanBuf }], sheetPath);
    assert.ok(sheet);
    assert.equal(sheet.tileCount, 1);
    assert.ok(fs.existsSync(sheetPath));
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
