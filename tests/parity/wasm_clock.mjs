/**
 * wasm_clock.mjs --- converts the clock parity cases to seconds through the wasm build, in Node
 *
 * Usage: `node wasm_clock.mjs <glue.js> <cases.f64> <out.f64>`. The cases file is one
 * little-endian float64 stream: the case count, then per case the length of the flat timeline,
 * the flat timeline, the count of counts and the counts. The output holds every case's seconds,
 * in order, as little-endian float64.
 *
 * Contains:
 *   readCases(): splits the case stream into flat timelines and their counts
 *   main(): converts every case with the glue's countToSecondsBatch and writes the seconds
 */

import { readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { resolve } from "node:path";

/**
 * Splits the case stream into flat timelines and their counts.
 *
 * @param stream - The float64 stream of the cases file.
 * @returns cases - One `{ timeline, counts }` pair of float64 views per case, in order.
 */
function readCases(stream) {
  const cases = [];
  let at = 1;
  for (let index = 0; index < stream[0]; index += 1) {
    const timelineLength = stream[at];
    const timeline = stream.subarray(at + 1, at + 1 + timelineLength);
    const countsLength = stream[at + 1 + timelineLength];
    const countsStart = at + 2 + timelineLength;
    cases.push({ timeline, counts: stream.subarray(countsStart, countsStart + countsLength) });
    at = countsStart + countsLength;
  }
  if (at !== stream.length) {
    throw new Error(`cases stream has ${stream.length - at} numbers left over`);
  }
  return cases;
}

/**
 * Converts every case with the glue's countToSecondsBatch and writes the seconds.
 */
function main() {
  const [gluePath, casesPath, outPath] = process.argv.slice(2);
  const { countToSecondsBatch } = createRequire(import.meta.url)(resolve(gluePath));
  const raw = readFileSync(casesPath);
  const stream = new Float64Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length));
  const seconds = readCases(stream).flatMap(({ timeline, counts }) => [
    ...countToSecondsBatch(timeline, counts),
  ]);
  writeFileSync(outPath, Buffer.from(new Float64Array(seconds).buffer));
}

main();
