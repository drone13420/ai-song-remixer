// TheFatRat — MAYDAY (TidalCycles / Strudel Algorave Remix @ 140 BPM, 64 cycles)
// 1 cycle = 1 bar (4 beats @ 140 BPM = 1.7143s) | Harmony: Dmaj7 -> Bm7 -> F#maj -> F#maj
import { stack, seq, cat, sine, rev } from '../../tidal_runner/node_modules/@strudel/core/index.mjs';
import { mini } from '../../tidal_runner/node_modules/@strudel/mini/index.mjs';

export function buildPattern() {
  // 4-bar chord roots & arpeggios locked to MAYDAY's real harmony
  const bassNotes = mini('<[d2!2 d3 d2] [b1!2 b2 b1] [fs2!2 fs3 fs2] [fs2 cs3 fs2 a2]>');
  const pluckArp = mini('<[d5 fs5 a5 cs6 a5 fs5 d5 a5] [b4 d5 fs5 b5 fs5 d5 b4 fs5] [cs5 fs5 as5 cs6 as5 fs5 cs5 as5] [cs5 fs5 as5 cs6 ds6 cs6 as5 fs5]>');
  const leadHook = mini('<[~ d5 ~ fs5 ~ a5 ~ fs5] [~ b4 ~ d5 ~ fs5 ~ d5] [~ cs5 ~ fs5 ~ as5 ~ cs6] [~ cs6 ~ as5 ~ fs5 gs5 fs5]>');
  const padChords = mini('<[d3,a3,cs4,fs4] [b2,fs3,a3,d4] [fs3,as3,cs4,fs4] [fs3,as3,cs4,fs4]>');

  // --- SECTION 1: INTRO (Cycles 0-8) — Euclidean plucks + jux(rev) stereo mirror ---
  const intro = stack(
    pluckArp.note().s('wgpluck').gain(0.55).jux(rev),
    mini('hh(7,16)').s().gain(0.32).pan(sine.range(0.25, 0.75)),
    padChords.note().s('pad').gain(0.22)
  );

  // --- SECTION 2: HOOK 1 & EUCLIDEAN BUILD (Cycles 8-24) ---
  const hook1 = stack(
    mini('bd(3,8), ~ cp ~ cp, hh*8').s().every(4, x => x.fast(2)).gain(0.85),
    bassNotes.note().s('moog').lpf(sine.range(900, 2800)).gain(0.72),
    padChords.note().s('pad').gain(0.24),
    pluckArp.note().s('wgpluck').mask(mini('1 0 1 1 0 1 0 1')).gain(0.35).pan(0.3)
  );

  const build1 = stack(
    mini('sd*8').s().every(2, x => x.fast(2)).gain(0.78),
    mini('bd*4').s().gain(0.82),
    bassNotes.note().s('moog').lpf(3400).gain(0.78),
    padChords.note().s('pad').gain(0.28)
  );

  // --- SECTION 3: DROP 1 (Cycles 24-40) — Polyrhythmic Algorave Breakbeat + Vocal Chops ---
  const drop1 = stack(
    mini('bd(5,16), ~ cp ~ cp, hh(11,16), ~ oh ~ oh').s().every(4, x => x.ply(2)).gain(0.95),
    mini('perc(5,8)').s().gain(0.48).jux(rev),
    bassNotes.note().s('moog').lpf(sine.range(1600, 4000)).gain(0.95),
    leadHook.note().s('lead').off(1 / 8, x => x.gain(0.42)).gain(0.72),
    mini('0 2 1 3 4 [5 7] 6 2').n().s('mayday_chop').gain(0.75).jux(rev),
    padChords.note().s('pad').gain(0.18)
  );

  // --- SECTION 4: BREAKDOWN (Cycles 40-48) — Dreamy Half-Time Polyrhythm ---
  const breakdown = stack(
    pluckArp.note().s('wgpluck').slow(2).gain(0.55).jux(rev),
    padChords.note().s('pad').gain(0.30),
    mini('~ ~ cp ~, hh(5,16)').s().gain(0.45),
    mini('0 ~ 2 ~ 4 ~ 6 ~').n().s('mayday_chop').gain(0.50).pan(0.65)
  );

  // --- SECTION 5: FINAL ALGORAVE DROP (Cycles 48-60) — Maximum Tidal Density ---
  const finalDrop = stack(
    mini('bd*4, ~ cp ~ cp, hh*16, ~ oh ~ oh').s().every(4, x => x.fast(2)).gain(1.0),
    mini('perc(7,16)').s().gain(0.55).jux(rev),
    bassNotes.note().s('moog').every(4, x => x.fast(2)).lpf(4200).gain(1.0),
    leadHook.note().s('lead').every(2, x => x.jux(rev)).gain(0.78),
    mini('0 1 [2 3] 4 5 [6 7] 3 1').n().s('mayday_chop').every(2, x => x.fast(2)).gain(0.82).jux(rev),
    pluckArp.note().s('wgpluck').gain(0.35),
    padChords.note().s('pad').gain(0.20)
  );

  // --- SECTION 6: OUTRO (Cycles 60-64) — Clean Wind-Down ---
  const outro = stack(
    pluckArp.note().s('wgpluck').slow(2).gain(0.45).jux(rev),
    padChords.note().s('pad').gain(0.22)
  );

  // Stitch exact 64-cycle arrangement using Tidal `cat` + `slow`:
  // 8 intro + 12 hook1 + 4 build1 + 16 drop1 + 8 breakdown + 12 finalDrop + 4 outro = 64 cycles!
  const timeline = [];
  for (let i = 0; i < 8; i++) timeline.push(intro);
  for (let i = 0; i < 12; i++) timeline.push(hook1);
  for (let i = 0; i < 4; i++) timeline.push(build1);
  for (let i = 0; i < 16; i++) timeline.push(drop1);
  for (let i = 0; i < 8; i++) timeline.push(breakdown);
  for (let i = 0; i < 12; i++) timeline.push(finalDrop);
  for (let i = 0; i < 4; i++) timeline.push(outro);

  return cat(...timeline);
}
