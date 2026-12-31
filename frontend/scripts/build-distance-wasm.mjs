/**
 * Writes src/untangle/distance.wasm.ts: two small WebAssembly functions that compare one molecule
 * with many, 16 bytes at a time (SIMD), which is about ten times as fast as plain JavaScript.
 * The instructions are listed below by their official names, so no compiler is needed.
 *
 *   node scripts/build-distance-wasm.mjs
 *
 * Both take (query, rows, count, width, out): byte addresses in the module's memory, ``width``
 * bytes per row (a multiple of 16), and write one int32 per row.
 *   int8  squared Euclidean distance between signed bytes
 *   bits  number of bits that differ
 */
import { writeFileSync } from 'node:fs';

const leb = (v) => {
  const out = [];
  do {
    const byte = v & 0x7f;
    v >>>= 7;
    out.push(v ? byte | 0x80 : byte);
  } while (v);
  return out;
};
const signed = (v) => {
  const out = [];
  for (;;) {
    const byte = v & 0x7f;
    v >>= 7;
    if ((v === 0 && !(byte & 0x40)) || (v === -1 && byte & 0x40)) return [...out, byte];
    out.push(byte | 0x80);
  }
};
const vector = (items) => [...leb(items.length), ...items.flat()];
const section = (id, body) => [id, ...leb(body.length), ...body];
const text = (s) => vector([...s].map((c) => [c.charCodeAt(0)]));

const I32 = 0x7f;
const V128 = 0x7b;
const EMPTY = 0x40;
const simd = (code, ...rest) => [0xfd, ...leb(code), ...rest];
const op = {
  'block': [0x02, EMPTY],
  'loop': [0x03, EMPTY],
  'end': [0x0b],
  'br_if': (depth) => [0x0d, ...leb(depth)],
  'local.get': (i) => [0x20, ...leb(i)],
  'local.set': (i) => [0x21, ...leb(i)],
  'local.tee': (i) => [0x22, ...leb(i)],
  'i32.store': [0x36, 2, 0],
  'i32.const': (v) => [0x41, ...signed(v)],
  'i32.eqz': [0x45],
  'i32.lt_u': [0x49],
  'i32.add': [0x6a],
  'i32.sub': [0x6b],
  'v128.load': simd(0, 4, 0),
  'v128.zero': simd(12, ...new Array(16).fill(0)),
  'i32x4.extract_lane': (lane) => simd(27, lane),
  'v128.xor': simd(81),
  'i8x16.popcnt': simd(98),
  'i16x8.extadd_pairwise_i8x16_u': simd(125),
  'i32x4.extadd_pairwise_i16x8_u': simd(127),
  'i16x8.extend_low_i8x16_s': simd(135),
  'i16x8.extend_high_i8x16_s': simd(136),
  'i16x8.sub': simd(145),
  'i32x4.add': simd(174),
  'i32x4.dot_i16x8_s': simd(186)
};
const code = (...lines) =>
  lines.flatMap((line) => {
    const [name, arg] = line.split(' ');
    const found = op[name];
    if (!found) throw new Error(`unknown instruction ${line}`);
    return typeof found === 'function' ? found(Number(arg)) : found;
  });

// Parameters, then locals.
const [query, rows, count, width, out, p, sum, a, b, d] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
const get = (i) => `local.get ${i}`;

/** Loops over the rows and over 16 bytes at a time; ``step`` leaves four int32 to add on the stack. */
const compare = (...step) => [
  ...vector([[1, I32], [4, V128]]), // p; sum, a, b, d
  ...code(
    'block',
    get(count), 'i32.eqz', 'br_if 0',
    'loop',
    'v128.zero', `local.set ${sum}`,
    'i32.const 0', `local.set ${p}`,
    'loop',
    get(query), get(p), 'i32.add', 'v128.load', `local.set ${a}`,
    get(rows), get(p), 'i32.add', 'v128.load', `local.set ${b}`,
    ...step,
    get(sum), 'i32x4.add', `local.set ${sum}`,
    get(p), 'i32.const 16', 'i32.add', `local.tee ${p}`, get(width), 'i32.lt_u', 'br_if 0',
    'end',
    get(out),
    get(sum), 'i32x4.extract_lane 0', get(sum), 'i32x4.extract_lane 1', 'i32.add',
    get(sum), 'i32x4.extract_lane 2', 'i32.add', get(sum), 'i32x4.extract_lane 3', 'i32.add',
    'i32.store',
    get(out), 'i32.const 4', 'i32.add', `local.set ${out}`,
    get(rows), get(width), 'i32.add', `local.set ${rows}`,
    get(count), 'i32.const 1', 'i32.sub', `local.tee ${count}`, 'br_if 0',
    'end',
    'end',
    'end'
  )
];
/** Squares of the differences of eight pairs of bytes, added up in twos. */
const squares = (half) => [
  get(a), `i16x8.extend_${half}_i8x16_s`, get(b), `i16x8.extend_${half}_i8x16_s`, 'i16x8.sub',
  `local.tee ${d}`, get(d), 'i32x4.dot_i16x8_s'
];
const int8 = compare(...squares('low'), ...squares('high'), 'i32x4.add');
const bits = compare(
  get(a), get(b), 'v128.xor', 'i8x16.popcnt', 'i16x8.extadd_pairwise_i8x16_u', 'i32x4.extadd_pairwise_i16x8_u'
);

const module = [
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  ...section(1, vector([[0x60, ...vector([[I32], [I32], [I32], [I32], [I32]]), 0]])),
  ...section(2, vector([[...text('env'), ...text('memory'), 0x02, 0x00, 0x01]])),
  ...section(3, vector([[0], [0]])),
  ...section(7, vector([[...text('int8'), 0x00, 0], [...text('bits'), 0x00, 1]])),
  ...section(10, vector([int8, bits].map((body) => [...leb(body.length), ...body])))
];
const bytes = Uint8Array.from(module);
if (!WebAssembly.validate(bytes)) await WebAssembly.compile(bytes); // throws and says what is wrong

writeFileSync(
  new URL('../src/untangle/distance.wasm.ts', import.meta.url),
  `/** Written by scripts/build-distance-wasm.mjs, which lists the instructions. */\nexport const DISTANCE_WASM =\n  '${Buffer.from(bytes).toString('base64')}';\n`
);
console.log(`${bytes.length} bytes`);
