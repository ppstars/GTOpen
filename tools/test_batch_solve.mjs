import assert from 'node:assert/strict';
import {
  SAVE_MODES, subsetSizes,
  normalizeFlopToken,
  parseFlopList,
  formatBytes,
  formatDuration,
  formatEta,
  defaultOutputDir,
  buildBatchRequest,
} from '../web/js/batch_solve.js';

// normalizeFlopToken
assert.equal(normalizeFlopToken('AsKd7c'), 'AsKd7c');
assert.equal(normalizeFlopToken('askd7c:1.0'), 'AsKd7c');
assert.equal(normalizeFlopToken('Qs9d4c:0.333'), 'Qs9d4c');
assert.equal(normalizeFlopToken('AsAs7c'), null); // duplicate card
assert.equal(normalizeFlopToken('1sKd7c'), null); // invalid rank
assert.equal(normalizeFlopToken('AsKd'), null);   // too short

// parseFlopList: mixed delimiters, Pio weights, duplicates, space-separated cards
{
  const res = parseFlopList(`
    AsKd7c:1.0
    Qs9d4c:0.5, Jh8h3s
    askd7c:0.25; 2c 2d 2h
    Tc9c8d 1.5
  `);
  assert.deepEqual(res.flops, ['AsKd7c', 'Qs9d4c', 'Jh8h3s', '2c2d2h', 'Tc9c8d']);
  assert.deepEqual(res.weights, [1, 0.5, 1, 1, 1.5]);
  assert.deepEqual(res.invalid, []);
  assert.equal(res.duplicates, 1);
}

// parseFlopList catches invalid tokens
{
  const res = parseFlopList('AsKd7c badflop Qs9d4c');
  assert.deepEqual(res.flops, ['AsKd7c', 'Qs9d4c']);
  assert.deepEqual(res.invalid, ['badflop']);
}

// Formatting helpers
assert.equal(formatBytes(0), '0 B');
assert.equal(formatBytes(512), '512 B');
assert.equal(formatBytes(1536), '1.5 KB');
assert.equal(formatBytes(12.5 * 1024 * 1024), '12.5 MB');
assert.equal(formatDuration(45), '45s');
assert.equal(formatDuration(125), '2m 5s');
assert.equal(formatDuration(3660), '1h 1m');
assert.equal(formatEta(60, 2, 10), '~4m left');
assert.equal(formatEta(60, 0, 10), '—');
assert.equal(defaultOutputDir('BTN vs BB SRP'), 'saves/BTN vs BB SRP');
assert.equal(SAVE_MODES.length, 5);

// buildBatchRequest with custom flops
{
  const spot = { board: 'AsKd7c', range_oop: 'AA', range_ip: 'KK', starting_pot: 60, effective_stack: 970 };
  const req = buildBatchRequest({
    name: 'my_batch',
    subset: 'custom',
    flopsText: 'AsKd7c:1.0\nQs9d4c:0.8',
    outputDir: 'C:\\poker\\PioSOLVER 3\\saves\\my_batch',
    saveMode: 'small_cfr',
    targetExploit: 0.3,
    maxSeconds: 300,
    skipExisting: true,
    spot,
  });
  assert.deepEqual(req.flops, ['AsKd7c:1', 'Qs9d4c:0.8']);
  assert.equal(req.subset, undefined);
  assert.equal(req.max_seconds, 300);
  assert.equal(req.output_dir, 'C:\\poker\\PioSOLVER 3\\saves\\my_batch');
  assert.equal(req.save_mode, 'small_cfr');
  assert.equal(req.skip_existing, true);
}

// buildBatchRequest with subset
{
  const spot = { board: 'AsKd7c', range_oop: 'AA', range_ip: 'KK', starting_pot: 60, effective_stack: 970 };
  const req = buildBatchRequest({
    name: 'srp95',
    subset: '95',
    flopsText: '',
    outputDir: '',
    saveMode: 'full_gto',
    targetExploit: 0.35,
    maxSeconds: 600,
    skipExisting: false,
    spot,
  });
  assert.equal(req.subset, 95);
  assert.equal(req.flops, undefined);
  assert.equal(req.max_seconds, 600);
  assert.equal(req.output_dir, 'saves/srp95');
  assert.equal(req.skip_existing, false);
}

// buildBatchRequest with compact_gto
{
  const spot = { board: 'AsKd7c', range_oop: 'AA', range_ip: 'KK', starting_pot: 60, effective_stack: 970 };
  const req = buildBatchRequest({
    name: 'compact95',
    subset: '95',
    flopsText: '',
    outputDir: '',
    saveMode: 'compact_gto',
    targetExploit: 0.35,
    maxSeconds: 600,
    skipExisting: true,
    spot,
  });
  assert.equal(req.save_mode, 'compact_gto');
  assert.equal(req.subset, 95);
}

// Pio subsets carry their own weighted boards, including sizes shared with legacy tasks.
assert.equal(subsetSizes.length, 108);
for (const size of subsetSizes) {
  const req = buildBatchRequest({ spot: {}, subset: 'pio-' + size });
  assert.equal(req.max_seconds, 3000);
  assert.equal(req.save_mode, 'compact_gto');
  assert.equal(req.subset, undefined);
  assert.equal(req.flops.length, Number(size));
  const parsed = parseFlopList(req.flops.join('\n'));
  assert.equal(parsed.flops.length, Number(size));
  assert.ok(parsed.weights.every(w => w > 0));
}
assert.equal(buildBatchRequest({ spot: {}, subset: 'pio-10' }).flops[0], 'Ks5h2s:15.76');

// Validation errors
assert.throws(() => buildBatchRequest({ spot: null }), /Configure/);
assert.throws(() => buildBatchRequest({ spot: { ranges: [] } }), /2-player/);
assert.throws(() => buildBatchRequest({ spot: {}, subset: 'custom', flopsText: '' }), /at least one flop/);
assert.throws(() => buildBatchRequest({ spot: {}, subset: 'custom', flopsText: 'notacard' }), /Invalid flop/);

console.log('batch_solve tests passed');
