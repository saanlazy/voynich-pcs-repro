#!/usr/bin/env node
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const {
  parseTokensFromZL3b,
  buildModel,
  generate,
  topSuffixesForCore,
  segment,
} = require('./pcs_token_generator.js');

function parseArgs(argv) {
  const args = argv.slice(2);
  const out = {
    input: args[0] || path.resolve(process.cwd(), '../data/raw/ZL3b_transcription.txt'),
    count: 200,
    seed: 42,
    prefix: null,
    core: null,
    probeCore: null,
    compare: false,
    outDir: path.resolve(process.cwd(), '../data/generated'),
  };

  for (let i = 1; i < args.length; i++) {
    if (args[i] === '--count') { out.count = Math.max(1, Number(args[i+1] || 200)); i++; }
    else if (args[i] === '--seed') { out.seed = Number(args[i+1] || 42); i++; }
    else if (args[i] === '--prefix') { out.prefix = String(args[i+1] || ''); i++; }
    else if (args[i] === '--core') { out.core = String(args[i+1] || ''); i++; }
    else if (args[i] === '--top-suffixes-core') { out.probeCore = String(args[i+1] || ''); i++; }
    else if (args[i] === '--compare') { out.compare = true; }
    else if (args[i] === '--output-dir') { out.outDir = path.resolve(process.cwd(), args[i+1] || '../data/generated'); i++; }
  }
  return out;
}

function ratio(n, d) { return d > 0 ? n / d : 0; }
function pct(v) { return `${(v * 100).toFixed(2)}%`; }

const cfg = parseArgs(process.argv);
const raw = fs.readFileSync(cfg.input, 'utf8');
const realTokens = parseTokensFromZL3b(raw);
const realSet = new Set(realTokens);
const model = buildModel(realTokens);
const generated = generate(model, {
  count: cfg.count,
  seed: cfg.seed,
  prefix: cfg.prefix,
  core: cfg.core,
});

let existing = 0;
let validNovel = 0;
const prefixCounts = new Map();
const coreSuffixCounts = new Map();
let confidenceSum = 0;

for (const tok of generated) {
  if (realSet.has(tok)) existing++;
  const seg = segment(tok);
  if (seg && seg.core && !realSet.has(tok)) validNovel++;
  if (seg) {
    prefixCounts.set(seg.prefix, (prefixCounts.get(seg.prefix) || 0) + 1);
    const k = `${seg.core}\u0000${seg.suffix}`;
    coreSuffixCounts.set(k, (coreSuffixCounts.get(k) || 0) + 1);
    const rows = model.pSuffixGivenCore.get(seg.core) || model.globalSuffixes;
    const total = rows.reduce((s, r) => s + r.weight, 0) || 1;
    const top = (rows[0] && rows[0].weight) || 0;
    confidenceSum += top / total;
  }
}

const topPrefixes = [...prefixCounts.entries()].sort((a, b) => b[1] - a[1]).slice(0, 10);
const topPairs = [...coreSuffixCounts.entries()].sort((a, b) => b[1] - a[1]).slice(0, 15);
const probe = cfg.probeCore || cfg.core;
const suffixProbe = probe ? topSuffixesForCore(model, probe, 10) : [];

fs.mkdirSync(cfg.outDir, { recursive: true });
const tokenPath = path.join(cfg.outDir, 'generated_tokens.txt');
const diagPath = path.join(cfg.outDir, 'generator_diagnostics.md');

fs.writeFileSync(tokenPath, `${generated.join('\n')}\n`);

const lines = [];
lines.push('# Generator Diagnostics');
lines.push('');
lines.push('## Configuration');
lines.push(`- count: ${generated.length}`);
lines.push(`- seed: ${cfg.seed}`);
lines.push(`- prefix override: ${cfg.prefix || '(none)'}`);
lines.push(`- core override: ${cfg.core || '(none)'}`);
lines.push('');
lines.push('## Coverage and validity');
lines.push(`- Existing in real tokens: ${existing} (${pct(ratio(existing, generated.length))})`);
lines.push(`- Novel but structurally valid: ${pct(ratio(validNovel, generated.length))}`);
lines.push(`- Suffix prediction confidence: ${ratio(confidenceSum, generated.length).toFixed(4)}`);
lines.push('');
lines.push('## Top prefix families used');
lines.push('| prefix | count | ratio |');
lines.push('| --- | --- | --- |');
for (const [p, c] of topPrefixes) lines.push(`| ${p} | ${c} | ${pct(ratio(c, generated.length))} |`);
lines.push('');
lines.push('## Top core-suffix pairs');
lines.push('| core | suffix | count | ratio |');
lines.push('| --- | --- | --- | --- |');
for (const [k, c] of topPairs) {
  const [core, suffix] = k.split('\u0000');
  lines.push(`| ${core} | ${suffix} | ${c} | ${pct(ratio(c, generated.length))} |`);
}
if (probe) {
  lines.push('');
  lines.push(`## Top suffix candidates for core: \`${probe}\``);
  lines.push('| suffix | count | probability |');
  lines.push('| --- | --- | --- |');
  for (const row of suffixProbe) lines.push(`| ${row.suffix} | ${row.count} | ${pct(row.probability)} |`);
}

fs.writeFileSync(diagPath, `${lines.join('\n')}\n`);

console.log(`Generated ${generated.length} tokens`);
if (cfg.compare) {
  console.log(`Existing overlap: ${pct(ratio(existing, generated.length))}`);
  console.log(`Novel structurally valid: ${pct(ratio(validNovel, generated.length))}`);
}
console.log(`Wrote: ${tokenPath}`);
console.log(`Wrote: ${diagPath}`);
