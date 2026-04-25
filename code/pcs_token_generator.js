const fs = require('node:fs');

function mulberry32(seed) {
  let t = seed >>> 0;
  return function random() {
    t += 0x6d2b79f5;
    let x = Math.imul(t ^ (t >>> 15), 1 | t);
    x ^= x + Math.imul(x ^ (x >>> 7), 61 | x);
    return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
  };
}

function cleanInlineMarkup(text) {
  return text
    .replace(/<![^>]*>/g, ' ')
    .replace(/<%>|<\$>|<->/g, ' ')
    .replace(/@\d+;/g, ' ')
    .replace(/\{([^}]*)\}/g, '$1')
    .replace(/\[([^\]:]+):[^\]]+\]/g, '$1')
    .replace(/\[([^\]]+)\]/g, '$1')
    .replace(/[.,;]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

function parseTokensFromZL3b(raw) {
  const lines = raw.split(/\r?\n/);
  const out = [];
  for (const line of lines) {
    const t = line.trim();
    if (!t || t.startsWith('#')) continue;
    const m = t.match(/^<[^>]+>\s*(.*)$/);
    if (!m) continue;
    const cleaned = cleanInlineMarkup(m[1]);
    if (!cleaned) continue;
    for (const tok of cleaned.split(/\s+/)) {
      const norm = tok
        .toLowerCase()
        .replace(/\{([^}]*)\}/g, '$1')
        .replace(/\[([^\]:]+):[^\]]+\]/g, '$1')
        .replace(/\[([^\]]+)\]/g, '$1')
        .replace(/@\d+;/g, '')
        .replace(/[<'!$%?]/g, '')
        .replace(/[^a-z]/g, '');
      if (norm.length > 0) out.push(norm);
    }
  }
  return out;
}

function segment(token) {
  if (token.length <= 3) return null;
  return { prefix: token.slice(0, 2), core: token.slice(2, -1), suffix: token.slice(-1) };
}

function addCount(map, key, amount = 1) {
  map.set(key, (map.get(key) || 0) + amount);
}

function toRows(map) {
  return [...map.entries()].map(([value, weight]) => ({ value, weight }));
}

function weightedSample(rows, random) {
  const total = rows.reduce((s, r) => s + r.weight, 0);
  if (total <= 0) return rows[0] ? rows[0].value : '';
  let r = random() * total;
  for (const row of rows) {
    r -= row.weight;
    if (r <= 0) return row.value;
  }
  return rows[rows.length - 1].value;
}

function buildModel(tokens) {
  const p = new Map();
  const cByP = new Map();
  const sByC = new Map();
  const gC = new Map();
  const gS = new Map();

  for (const token of tokens) {
    const seg = segment(token);
    if (!seg || !seg.core) continue;
    addCount(p, seg.prefix);
    addCount(gC, seg.core);
    addCount(gS, seg.suffix);
    if (!cByP.has(seg.prefix)) cByP.set(seg.prefix, new Map());
    if (!sByC.has(seg.core)) sByC.set(seg.core, new Map());
    addCount(cByP.get(seg.prefix), seg.core);
    addCount(sByC.get(seg.core), seg.suffix);
  }

  return {
    pPrefix: toRows(p),
    pCoreGivenPrefix: new Map([...cByP.entries()].map(([k, v]) => [k, toRows(v)])),
    pSuffixGivenCore: new Map([...sByC.entries()].map(([k, v]) => [k, toRows(v)])),
    globalCores: toRows(gC),
    globalSuffixes: toRows(gS),
  };
}

function generate(model, options = {}) {
  const count = options.count || 100;
  const random = mulberry32(options.seed || 42);
  const forcedPrefix = options.prefix || null;
  const forcedCore = options.core || null;
  const out = [];
  for (let i = 0; i < count; i++) {
    const prefix = forcedPrefix || weightedSample(model.pPrefix, random);
    const core = forcedCore || weightedSample(model.pCoreGivenPrefix.get(prefix) || model.globalCores, random);
    const suffix = weightedSample(model.pSuffixGivenCore.get(core) || model.globalSuffixes, random);
    out.push(prefix + core + suffix);
  }
  return out;
}

function topSuffixesForCore(model, core, topN = 10) {
  const rows = model.pSuffixGivenCore.get(core) || [];
  const total = rows.reduce((s, r) => s + r.weight, 0) || 1;
  return rows
    .sort((a, b) => b.weight - a.weight)
    .slice(0, topN)
    .map((r) => ({ suffix: r.value, count: r.weight, probability: r.weight / total }));
}

module.exports = {
  parseTokensFromZL3b,
  buildModel,
  generate,
  topSuffixesForCore,
  segment,
};
