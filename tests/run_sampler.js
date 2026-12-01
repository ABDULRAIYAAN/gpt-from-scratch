// Test helper for top-p in web/engine.js: node run_sampler.js job.json
// The job file holds:
//   masks:   [{p: [...], topP}]  -> nucleusMask(p, topP) for each, as 0/1 lists
//   blob:    weights from export_web.weights_blob (optional; the rest needs it)
//   runs:    [{prompt: [ids], temperature, topP, seed, n}]
// For each run a session starts on the prompt and writes n tokens with pick(), drawing
// from a seeded generator so Python can replay the draws. Every step reports the plain
// probabilities, the top-p ones the page shows, the random number used and the id picked.
// With topP null the call leaves top-p out entirely, the way older pages call pick().
// `same` says whether a generator with that seed writes the same ids as the session.
const fs = require('fs');
const path = require('path');
const { createGPT, nucleusMask } = require(path.join(__dirname, '..', 'web', 'engine.js'));

// mulberry32: a small seeded generator, so a run can be repeated exactly.
function seeded(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const job = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const out = { masks: (job.masks || []).map(m => Array.from(nucleusMask(Float64Array.from(m.p), m.topP))) };

// Errors for bad top-p values, as messages (or null when it was accepted).
out.errors = (job.badTopP || []).map(v => { try { nucleusMask([0.5, 0.5], v); return null; } catch (e) { return e.message; } });

if (job.blob) {
  const gpt = createGPT(job.blob);
  out.runs = job.runs.map(r => {
    const rand = seeded(r.seed), s = gpt.session(r.prompt), steps = [];
    for (let i = 0; i < r.n; i++) {
      const raw = Array.from(s.probs(r.temperature));
      const shown = r.topP === null ? raw : Array.from(s.probs(r.temperature, r.topP));
      let u = 0;
      const logged = () => (u = rand());
      const id = r.topP === null ? s.pick(r.temperature, 0, logged) : s.pick(r.temperature, 0, logged, r.topP);
      steps.push({ raw, shown, u, id });
      s.push(id);
    }
    const g = gpt.generator(r.prompt, r.topP === null
      ? { temperature: r.temperature, rand: seeded(r.seed) }
      : { temperature: r.temperature, rand: seeded(r.seed), topP: r.topP });
    const ids = Array.from({ length: r.n }, () => g.next());
    return { steps, same: ids.every((t, i) => t === steps[i].id) };
  });
}
console.log(JSON.stringify(out));
