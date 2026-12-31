/**
 * Writes src/untangle/distance.wasm.ts: small WebAssembly functions that compare one molecule with
 * many, 16 bytes at a time (SIMD), which is about ten times as fast as plain JavaScript.
 * The instructions are listed below by their official names, so no compiler is needed.
 *
 *   node scripts/build-distance-wasm.mjs
 *
 * They write one int32 per molecule:
 *   int8  squared Euclidean distance between signed bytes
 *   bits  number of bits that differ
 * and take (query, rows, count, width, out): byte addresses in the module's memory, ``width`` bytes
 * per row (a multiple of 16).
 *
 * int8Listed and bitsListed take (query, ids, count, width, out, far): the rows are those whose
 * numbers are at ``ids``. A comparison ends as soon as the distance has reached ``far``, which is
 * checked every 64 bytes for int8 (``width`` is a multiple of that) and every 16 for bits.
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
  'i32.load': [0x28, 2, 0],
  'i32.store': [0x36, 2, 0],
  'i32.const': (v) => [0x41, ...signed(v)],
  'i32.eqz': [0x45],
  'i32.lt_u': [0x49],
  'i32.ge_u': [0x4f],
  'i32.add': [0x6a],
  'i32.sub': [0x6b],
  'i32.mul': [0x6c],
  'v128.load': simd(0, 4, 0),
  /** From this many bytes after the address. */
  'v128.load+': (offset) => simd(0, 4, ...leb(offset)),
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

// Parameters of both kinds of function, then locals.
const [query, rows, count, width, out] = [0, 1, 2, 3, 4];
const ids = rows;
const get = (i) => `local.get ${i}`;
const set = (i) => `local.set ${i}`;
const tee = (i) => `local.tee ${i}`;

/** What is done with 16 bytes of each molecule: leaves four int32 to add on the stack. */
const kinds = {
  int8: (a, b, d) => {
    // Squares of the differences of eight pairs of bytes, added up in twos.
    const squares = (half) => [
      get(a), `i16x8.extend_${half}_i8x16_s`, get(b), `i16x8.extend_${half}_i8x16_s`, 'i16x8.sub',
      tee(d), get(d), 'i32x4.dot_i16x8_s'
    ];
    return [...squares('low'), ...squares('high'), 'i32x4.add'];
  },
  bits: (a, b) => [
    get(a), get(b), 'v128.xor', 'i8x16.popcnt', 'i16x8.extadd_pairwise_i8x16_u', 'i32x4.extadd_pairwise_i16x8_u'
  ]
};
const total = (sum) => [0, 1, 2, 3].flatMap((l) => [get(sum), `i32x4.extract_lane ${l}`, ...(l ? ['i32.add'] : [])]);
const add = (to, bytes) => [get(to), `i32.const ${bytes}`, 'i32.add'];

/** Loops over the rows and over 16 bytes at a time. */
const inARow = (kind) => {
  const [p, sum, a, b, d] = [5, 6, 7, 8, 9];
  return [
    ...vector([[1, I32], [4, V128]]),
    ...code(
      'block',
      get(count), 'i32.eqz', 'br_if 0',
      'loop',
      'v128.zero', set(sum),
      'i32.const 0', set(p),
      'loop',
      get(query), get(p), 'i32.add', 'v128.load', set(a),
      get(rows), get(p), 'i32.add', 'v128.load', set(b),
      ...kind(a, b, d),
      get(sum), 'i32x4.add', set(sum),
      ...add(p, 16), tee(p), get(width), 'i32.lt_u', 'br_if 0',
      'end',
      get(out), ...total(sum), 'i32.store',
      ...add(out, 4), set(out),
      get(rows), get(width), 'i32.add', set(rows),
      get(count), 'i32.const 1', 'i32.sub', tee(count), 'br_if 0',
      'end',
      'end',
      'end'
    )
  ];
};

/** Loops over the ids and over ``block`` bytes at a time, after each of which it may give up. */
const listed = (kind, block) => {
  const [far, q, row, p, so, sum, a, b, d] = [5, 6, 7, 8, 9, 10, 11, 12, 13];
  const offsets = Array.from({ length: block / 16 }, (_, i) => 16 * i);
  return [
    ...vector([[4, I32], [4, V128]]),
    ...code(
      'block',
      get(count), 'i32.eqz', 'br_if 0',
      'loop',
      get(ids), 'i32.load', get(width), 'i32.mul', set(row),
      get(query), set(q),
      'v128.zero', set(sum),
      'i32.const 0', set(p),
      'block',
      'loop',
      ...offsets.flatMap((offset) => [
        get(q), `v128.load+ ${offset}`, set(a),
        get(row), `v128.load+ ${offset}`, set(b),
        ...kind(a, b, d),
        get(sum), 'i32x4.add', set(sum)
      ]),
      ...total(sum), tee(so), get(far), 'i32.ge_u', 'br_if 1',
      ...add(q, block), set(q),
      ...add(row, block), set(row),
      ...add(p, block), tee(p), get(width), 'i32.lt_u', 'br_if 0',
      'end',
      'end',
      get(out), get(so), 'i32.store',
      ...add(out, 4), set(out),
      ...add(ids, 4), set(ids),
      get(count), 'i32.const 1', 'i32.sub', tee(count), 'br_if 0',
      'end',
      'end',
      'end'
    )
  ];
};

const functions = [
  ['int8', 0, inARow(kinds.int8)],
  ['bits', 0, inARow(kinds.bits)],
  ['int8Listed', 1, listed(kinds.int8, 64)],
  ['bitsListed', 1, listed(kinds.bits, 16)]
];
/** A function type: this many int32 parameters and no result. */
const type = (parameters) => [0x60, ...vector(new Array(parameters).fill([I32])), 0];
const module = [
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  ...section(1, vector([type(5), type(6)])),
  ...section(2, vector([[...text('env'), ...text('memory'), 0x02, 0x00, 0x01]])),
  ...section(3, vector(functions.map(([, of]) => [of]))),
  ...section(7, vector(functions.map(([name], i) => [...text(name), 0x00, i]))),
  ...section(10, vector(functions.map(([, , body]) => [...leb(body.length), ...body])))
];
const bytes = Uint8Array.from(module);
if (!WebAssembly.validate(bytes)) await WebAssembly.compile(bytes); // throws and says what is wrong

writeFileSync(
  new URL('../src/untangle/distance.wasm.ts', import.meta.url),
  `/** Written by scripts/build-distance-wasm.mjs, which lists the instructions. */\nexport const DISTANCE_WASM =\n  '${Buffer.from(bytes).toString('base64')}';\n`
);
console.log(`${bytes.length} bytes`);
