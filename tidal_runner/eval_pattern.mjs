// Evaluates a TidalCycles / Strudel pattern module over [0, cycles) and emits JSON haps.
import fs from 'fs';
import path from 'path';
import { pathToFileURL } from 'url';

const [patternFile, cyclesArg, outJson] = process.argv.slice(2);
if (!patternFile || !cyclesArg || !outJson) {
  console.error('Usage: node eval_pattern.mjs <pattern.mjs> <num_cycles> <out.json>');
  process.exit(1);
}

const numCycles = Number(cyclesArg);
const mod = await import(pathToFileURL(path.resolve(patternFile)).href);
const pattern = await mod.buildPattern();

const haps = pattern.queryArc(0, numCycles);
const events = [];
for (const h of haps) {
  // Only trigger on hap onset (whole.begin == part.begin) so continuous/split haps don't double-fire
  if (h.whole && h.whole.begin.valueOf() < h.part.begin.valueOf() - 1e-9) {
    continue;
  }
  const begin = h.whole ? h.whole.begin.valueOf() : h.part.begin.valueOf();
  const end = h.whole ? h.whole.end.valueOf() : h.part.end.valueOf();
  if (begin < 0 || begin >= numCycles) continue;
  events.push({
    begin,
    end: Math.min(numCycles, end),
    dur: Math.max(0.01, end - begin),
    value: h.value,
  });
}

events.sort((a, b) => a.begin - b.begin);
fs.writeFileSync(outJson, JSON.stringify({ cycles: numCycles, count: events.length, events }, null, 2));
console.log(`Evaluated ${events.length} Tidal haps across ${numCycles} cycles -> ${outJson}`);
