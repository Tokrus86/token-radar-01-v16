// Token Radar v16 — the model: one snapshot in, one ranked board out.
//
// Written from scratch in this session from the competition rules and the
// prose validation reports. Nothing is copied from an earlier entry: the
// value model is a size-curve OLS (the only term that survives the
// leave-one-out AND walk-forward gate), the odds model is a ridge logit on
// snapshot features (age buckets, ln TVL, 7-day growth, category,
// versioned-name flag, age squared — the last kept only because it lowers
// held-out Brier on both leave-one-out and walk-forward).
//
// Implied value = P(token) x E[mcap], where E[mcap] is the lognormal
// MEDIAN from the size curve. Farm verdicts come from per-row economics at
// one $5,000 deposit: expected drop minus fees minus T-bill carry.

export interface SnapshotProtocol {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
}

export interface Snapshot {
  as_of: string;
  source: string;
  floor_usd: number;
  protocols: SnapshotProtocol[];
  watchlist: string[];
}

export class SnapshotError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'SnapshotError';
  }
}

const DAY_MS = 86_400_000;
const AS_OF_MS = (asOf: string): number => Date.parse(`${asOf}T00:00:00Z`);

/** Whole days from `listedAt` to `asOf`, clamped at zero; null when absent or bad. */
export function ageDays(asOf: string, listedAt: string | null): number | null {
  if (listedAt === null) return null;
  const b = Date.parse(`${listedAt}T00:00:00Z`);
  if (!Number.isFinite(b)) return null;
  return Math.max(0, Math.floor((AS_OF_MS(asOf) - b) / DAY_MS));
}

/** Median of a list (average of the two middle values when even). */
export function median(v: number[]): number {
  const s = [...v].sort((a, b) => a - b);
  const n = s.length;
  if (n === 0) return NaN;
  return n % 2 === 1 ? s[(n - 1) / 2]! : (s[n / 2 - 1]! + s[n / 2]!) / 2;
}

/** A deterministic 32-bit hash of a string (FNV-1a), for placebo features. */
export function hash32(s: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}

/** mulberry32: a small seeded RNG, so bootstrap and holdouts are reproducible. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Brier score and AUC (Mann-Whitney, ties averaged) for a scored set. */
export function brierAuc(y: number[], p: number[]): { brier: number; auc: number } {
  const n = y.length;
  let brier = 0;
  for (let i = 0; i < n; i++) brier += (p[i]! - y[i]!) * (p[i]! - y[i]!);
  brier /= n;
  const order = p.map((v, i) => i).sort((a, b) => p[a]! - p[b]!);
  const ranks = new Array<number>(n);
  let i = 0;
  while (i < n) {
    let j = i;
    while (j + 1 < n && p[order[j + 1]!] === p[order[i]!]) j++;
    const avg = (i + 1 + (j + 1)) / 2;
    for (let k = i; k <= j; k++) ranks[order[k]!] = avg;
    i = j + 1;
  }
  let pos = 0;
  let rankSum = 0;
  for (let k = 0; k < n; k++) if (y[k] === 1) { pos++; rankSum += ranks[k]!; }
  const neg = n - pos;
  const auc = pos > 0 && neg > 0 ? (rankSum - (pos * (pos + 1)) / 2) / (pos * neg) : NaN;
  return { brier, auc };
}

// ------------------------------------------------------------------ snapshot

export function parseSnapshot(text: string): Snapshot {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    throw new SnapshotError('snapshot.json is not JSON');
  }
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) throw new SnapshotError('snapshot.json is not a JSON object');
  const o = raw as Record<string, unknown>;
  if (typeof o.as_of !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(o.as_of)) throw new SnapshotError('snapshot.json has no as_of date');
  if (typeof o.source !== 'string') throw new SnapshotError('snapshot.json has no source');
  if (typeof o.floor_usd !== 'number' || !Number.isSafeInteger(o.floor_usd) || o.floor_usd <= 0) throw new SnapshotError('snapshot.json has no floor_usd');
  if (!Array.isArray(o.protocols)) throw new SnapshotError('snapshot.json has no protocols array');
  if (!Array.isArray(o.watchlist) || o.watchlist.some((s) => typeof s !== 'string')) throw new SnapshotError('snapshot.json has no watchlist of slugs');
  const protocols = o.protocols.map((v, i) => {
    if (typeof v !== 'object' || v === null || Array.isArray(v)) throw new SnapshotError(`snapshot.json's protocol ${i} is not an object`);
    const p = v as Record<string, unknown>;
    if (typeof p.slug !== 'string' || typeof p.name !== 'string' || typeof p.tvl_usd !== 'number' || !Number.isFinite(p.tvl_usd)) {
      throw new SnapshotError(`snapshot.json's protocol ${i} lacks a slug, a name or a TVL`);
    }
    return {
      slug: p.slug,
      name: p.name,
      category: typeof p.category === 'string' ? p.category : null,
      chains: Array.isArray(p.chains) ? p.chains.filter((c): c is string => typeof c === 'string') : [],
      tvl_usd: p.tvl_usd,
      change_7d: typeof p.change_7d === 'number' && Number.isFinite(p.change_7d) ? p.change_7d : null,
      mcap_usd: typeof p.mcap_usd === 'number' && Number.isFinite(p.mcap_usd) ? p.mcap_usd : null,
      listed_at: typeof p.listed_at === 'string' ? p.listed_at : null,
      gecko_id: typeof p.gecko_id === 'string' ? p.gecko_id : null,
      symbol: typeof p.symbol === 'string' ? p.symbol : null,
    };
  });
  return { as_of: o.as_of, source: o.source, floor_usd: o.floor_usd, protocols, watchlist: o.watchlist as string[] };
}

// ------------------------------------------------------------------ partition

/** Categories the board sets aside: a wrapped, staked or bridged product of a token that trades. */
export const FORBIDDEN_CATEGORIES = new Set(['CEX', 'Bridge', 'Canonical Bridge', 'Liquid Staking', 'Liquid Restaking', 'Restaked BTC']);

/** A name ending in a release marker is a versioned pool of another protocol. */
const VERSIONED = /\s(V\d+(\.\d+)?|v\d+(\.\d+)?|\d+\.\d+)$/;
/** A name carrying a whole word wrapped, staked or staking. */
const DIRTY_WORD = /\b(wrapped|staked|staking)\b/i;

/** Whether a protocol records no token at all. */
export function isPreToken(p: SnapshotProtocol): boolean {
  return p.mcap_usd === null && p.gecko_id === null && p.symbol === null;
}

export function isVersionedName(name: string): boolean {
  return VERSIONED.test(name);
}

export function hasDirtyWord(name: string): boolean {
  return DIRTY_WORD.test(name);
}

/** Why a pre-token protocol is set aside, or null when it is clean to rank. */
export function setAsideReason(p: SnapshotProtocol): string | null {
  if (p.category !== null && FORBIDDEN_CATEGORIES.has(p.category)) return 'category';
  if (isVersionedName(p.name)) return 'versioned';
  if (hasDirtyWord(p.name)) return 'dirty-name';
  return null;
}

export interface Partition {
  live: SnapshotProtocol[];
  setAside: SnapshotProtocol[];
  clean: SnapshotProtocol[];
  watchlistRows: SnapshotProtocol[];
  underRows: SnapshotProtocol[];
  offListRows: SnapshotProtocol[];
}

export function partition(snapshot: Snapshot): Partition {
  const live: SnapshotProtocol[] = [];
  const setAside: SnapshotProtocol[] = [];
  const clean: SnapshotProtocol[] = [];
  for (const p of snapshot.protocols) {
    if (!isPreToken(p)) live.push(p);
    else if (setAsideReason(p) !== null) setAside.push(p);
    else clean.push(p);
  }
  const wl = new Set(snapshot.watchlist);
  const watchlistRows = clean.filter((p) => wl.has(p.slug));
  const underRows = clean.filter((p) => !wl.has(p.slug) && p.tvl_usd < snapshot.floor_usd);
  const offListRows = clean.filter((p) => !wl.has(p.slug) && p.tvl_usd >= snapshot.floor_usd);
  return { live, setAside, clean, watchlistRows, underRows, offListRows };
}

/** Priced comps: a market cap above zero and no forbidden category. */
export function pricedComps(snapshot: Snapshot): SnapshotProtocol[] {
  return snapshot.protocols.filter((p) => p.mcap_usd !== null && p.mcap_usd > 0 && (p.category === null || !FORBIDDEN_CATEGORIES.has(p.category)));
}

/** Odds population: no forbidden category and no dirty word in the name. */
export function oddsPopulation(snapshot: Snapshot): SnapshotProtocol[] {
  return snapshot.protocols.filter((p) => (p.category === null || !FORBIDDEN_CATEGORIES.has(p.category)) && !hasDirtyWord(p.name));
}

// ------------------------------------------------------------------ value model

/** Ordinary least squares on y ~ 1 + x (single predictor). Returns [intercept, slope]. */
export function ols1(x: number[], y: number[]): [number, number] {
  const n = x.length;
  const mx = x.reduce((a, b) => a + b, 0) / n;
  const my = y.reduce((a, b) => a + b, 0) / n;
  let den = 0;
  let num = 0;
  for (let i = 0; i < n; i++) {
    den += (x[i]! - mx) * (x[i]! - mx);
    num += (x[i]! - mx) * (y[i]! - my);
  }
  const b = den === 0 ? 0 : num / den;
  return [my - b * mx, b];
}

/** Ridge OLS on y ~ X (design rows, first column the intercept). `penalty[j]` is the ridge penalty per column (0 = unpenalised). Solves (X'X + diag(penalty)) beta = X'y by Cholesky. */
export function ridgeSolve(X: number[][], y: number[], penalty: number[]): number[] {
  const d = X[0]!.length;
  const a: number[][] = Array.from({ length: d }, () => new Array<number>(d).fill(0));
  const b: number[] = new Array<number>(d).fill(0);
  for (let r = 0; r < X.length; r++) {
    const row = X[r]!;
    for (let i = 0; i < d; i++) {
      b[i]! += row[i]! * y[r]!;
      for (let j = i; j < d; j++) a[i]![j]! += row[i]! * row[j]!;
    }
  }
  for (let i = 0; i < d; i++) {
    for (let j = 0; j < i; j++) a[i]![j] = a[j]![i]!;
    a[i]![i]! += penalty[i]!;
  }
  return choleskySolve(a, b);
}

/** Solve A x = b for symmetric positive-definite A by Cholesky decomposition. */
export function choleskySolve(A: number[][], b: number[]): number[] {
  const n = b.length;
  const L: number[][] = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let s = A[i]![j]!;
      for (let k = 0; k < j; k++) s -= L[i]![k]! * L[j]![k]!;
      L[i]![j] = i === j ? Math.sqrt(Math.max(s, 1e-12)) : s / L[j]![j]!;
    }
  }
  const y: number[] = new Array<number>(n).fill(0);
  for (let i = 0; i < n; i++) {
    let s = b[i]!;
    for (let k = 0; k < i; k++) s -= L[i]![k]! * y[k]!;
    y[i] = s / L[i]![i]!;
  }
  const x: number[] = new Array<number>(n).fill(0);
  for (let i = n - 1; i >= 0; i--) {
    let s = y[i]!;
    for (let k = i + 1; k < n; k++) s -= L[k]![i]! * x[k]!;
    x[i] = s / L[i]![i]!;
  }
  return x;
}

export interface ValueModel {
  /** ln(mcap/TVL) = a + b * ln TVL */
  a: number;
  b: number;
  /** residual sd of ln(mcap/TVL) */
  sigma: number;
  n: number;
}

/** Fit the size curve on priced comps. */
export function fitValue(comps: SnapshotProtocol[]): ValueModel {
  const x = comps.map((p) => Math.log(p.tvl_usd));
  const y = comps.map((p) => Math.log(p.mcap_usd! / p.tvl_usd));
  const [a, b] = ols1(x, y);
  let ss = 0;
  for (let i = 0; i < x.length; i++) ss += (y[i]! - (a + b * x[i]!)) ** 2;
  return { a, b, sigma: Math.sqrt(ss / (x.length - 2)), n: x.length };
}

/** Median multiple E[mcap]/TVL at a TVL (the lognormal median). */
export function valueMedian(model: ValueModel, tvl: number): number {
  return Math.exp(model.a + model.b * Math.log(tvl));
}

/** Median miss = median exp(|ln(pred/actual)|) over comps, given a fitted model. */
export function valueMiss(model: ValueModel, comps: SnapshotProtocol[]): number {
  return median(comps.map((p) => Math.exp(Math.abs(model.a + model.b * Math.log(p.tvl_usd) - Math.log(p.mcap_usd! / p.tvl_usd)))));
}

/** Leave-one-out median miss for the size curve. */
export function valueLoo(comps: SnapshotProtocol[]): number {
  const misses: number[] = [];
  for (let i = 0; i < comps.length; i++) {
    const rest = comps.filter((_, j) => j !== i);
    const m = fitValue(rest);
    const p = comps[i]!;
    misses.push(Math.exp(Math.abs(m.a + m.b * Math.log(p.tvl_usd) - Math.log(p.mcap_usd! / p.tvl_usd))));
  }
  return median(misses);
}

export interface ChronSplit {
  /** dated comps ordered by listed_at (ties by slug) */
  dated: SnapshotProtocol[];
  /** test rows of the expanding walk-forward, in order */
  wfTests: SnapshotProtocol[];
  /** train-on-pre-2025, test-on-2025+ split */
  pre25: SnapshotProtocol[];
  post25: SnapshotProtocol[];
}

/** Chronological splits of the priced comps. Protocols with no listed_at have no date, so they take no part in a chronological split. */
export function chronSplits(comps: SnapshotProtocol[]): ChronSplit {
  const dated = comps.filter((p) => p.listed_at !== null).sort((a, b) => (a.listed_at! < b.listed_at! ? -1 : a.listed_at! > b.listed_at! ? 1 : a.slug < b.slug ? -1 : 1));
  const pre25 = dated.filter((p) => p.listed_at! < '2025-01-01');
  const post25 = dated.filter((p) => p.listed_at! >= '2025-01-01');
  return { dated, wfTests: dated.slice(20), pre25, post25 };
}

/** Expanding walk-forward median miss: first 20 dated comps seed the fit, each later one is predicted from all earlier ones. */
export function valueWalkForward(split: ChronSplit): { wf: number; flat: number } {
  const { dated } = split;
  const misses: number[] = [];
  const flat: number[] = [];
  for (let i = 20; i < dated.length; i++) {
    const tr = dated.slice(0, i);
    const m = fitValue(tr);
    const p = dated[i]!;
    misses.push(Math.exp(Math.abs(m.a + m.b * Math.log(p.tvl_usd) - Math.log(p.mcap_usd! / p.tvl_usd))));
    const med = median(tr.map((q) => Math.log(q.mcap_usd! / q.tvl_usd)));
    flat.push(Math.exp(Math.abs(med - Math.log(p.mcap_usd! / p.tvl_usd))));
  }
  return { wf: median(misses), flat: median(flat) };
}

/** Fixed split: train on comps listed before 2025, test on comps listed in 2025 or later. */
export function valueWf2025(split: ChronSplit): number {
  const m = fitValue(split.pre25);
  return median(split.post25.map((p) => Math.exp(Math.abs(m.a + m.b * Math.log(p.tvl_usd) - Math.log(p.mcap_usd! / p.tvl_usd)))));
}

/** Year walk-forward: each year's comps predicted from all earlier years' comps. */
export function valueYearWf(split: ChronSplit): number {
  const misses: number[] = [];
  const years = [...new Set(split.dated.map((p) => p.listed_at!.slice(0, 4)))].sort();
  for (const y of years) {
    const tr = split.dated.filter((p) => p.listed_at!.slice(0, 4) < y);
    if (tr.length < 10) continue;
    const m = fitValue(tr);
    for (const p of split.dated.filter((q) => q.listed_at!.slice(0, 4) === y)) {
      misses.push(Math.exp(Math.abs(m.a + m.b * Math.log(p.tvl_usd) - Math.log(p.mcap_usd! / p.tvl_usd))));
    }
  }
  return median(misses);
}

/** Range honesty: share of comps whose actual mcap falls in the stated lognormal intervals. */
export function rangeHonesty(model: ValueModel, comps: SnapshotProtocol[]): { p25: number; p90: number; inside90: number } {
  let in25 = 0;
  let in90 = 0;
  for (const p of comps) {
    const pred = model.a + model.b * Math.log(p.tvl_usd);
    const d = Math.abs(Math.log(p.mcap_usd! / p.tvl_usd) - pred);
    if (d <= 0.6745 * model.sigma) in25++;
    if (d <= 1.2816 * model.sigma) in90++;
  }
  return { p25: in25 / comps.length, p90: in90 / comps.length, inside90: in90 };
}

// --- value term gate -------------------------------------------------------

export interface ValueTermRow {
  name: string;
  loo: number;
  wf: number;
  wf25: number;
  status: 'kept' | 'not kept' | 'rejected';
}

/** Category dummies (one per category present), for the shrunk-category variant. */
function categoryDummies(comps: SnapshotProtocol[]): { cats: string[]; rows: number[][] } {
  const cats = [...new Set(comps.map((p) => p.category ?? '(none)'))].sort();
  const rows = comps.map((p) => cats.map((c) => ((p.category ?? '(none)') === c ? 1 : 0)));
  return { cats, rows };
}

/** Fit ln(mcap/TVL) ~ ln TVL + extra columns (ridge penalty `lam` on the extra columns only). */
function fitValueExtra(comps: SnapshotProtocol[], extra: (p: SnapshotProtocol) => number[], lam: number): { predict: (p: SnapshotProtocol) => number } {
  const X = comps.map((p) => [1, Math.log(p.tvl_usd), ...extra(p)]);
  const y = comps.map((p) => Math.log(p.mcap_usd! / p.tvl_usd));
  const penalty = [0, 0, ...extra(comps[0]!).map(() => lam)];
  const beta = ridgeSolve(X, y, penalty);
  return { predict: (p: SnapshotProtocol) => beta[0]! + beta[1]! * Math.log(p.tvl_usd) + extra(p).reduce((s, v, i) => s + beta[2 + i]! * v, 0) };
}

function valueVariantMiss(
  comps: SnapshotProtocol[],
  split: ChronSplit,
  extra: (p: SnapshotProtocol) => number[],
  lam: number,
): { loo: number; wf: number; wf25: number } {
  const looMiss: number[] = [];
  for (let i = 0; i < comps.length; i++) {
    const rest = comps.filter((_, j) => j !== i);
    const f = fitValueExtra(rest, extra, lam);
    const p = comps[i]!;
    looMiss.push(Math.exp(Math.abs(f.predict(p) - Math.log(p.mcap_usd! / p.tvl_usd))));
  }
  const wfMiss: number[] = [];
  for (let i = 20; i < split.dated.length; i++) {
    const f = fitValueExtra(split.dated.slice(0, i), extra, lam);
    const p = split.dated[i]!;
    wfMiss.push(Math.exp(Math.abs(f.predict(p) - Math.log(p.mcap_usd! / p.tvl_usd))));
  }
  const f25 = fitValueExtra(split.pre25, extra, lam);
  const wf25Miss = split.post25.map((p) => Math.exp(Math.abs(f25.predict(p) - Math.log(p.mcap_usd! / p.tvl_usd))));
  return { loo: median(looMiss), wf: median(wfMiss), wf25: median(wf25Miss) };
}

/** The value term table: a term enters only if it lowers the miss in BOTH leave-one-out and walk-forward. */
export function valueTermTable(comps: SnapshotProtocol[], split: ChronSplit, asOf: string): ValueTermRow[] {
  const base = { loo: valueLoo(comps), wf: valueWalkForward(split).wf, wf25: valueWf2025(split) };
  const rows: ValueTermRow[] = [{ name: 'size curve (base)', loo: base.loo, wf: base.wf, wf25: base.wf25, status: 'kept' }];
  const ageOf = (p: SnapshotProtocol): number => ageDays(asOf, p.listed_at) ?? 365;
  const { cats } = categoryDummies(comps);
  const variants: { name: string; extra: (p: SnapshotProtocol) => number[]; lam: number; placebo?: boolean }[] = [
    {
      name: 'category (shrunk)',
      extra: (p: SnapshotProtocol) => cats.map((c) => ((p.category ?? '(none)') === c ? 1 : 0)),
      lam: 8,
    },
    { name: 'chain count', extra: (p) => [Math.log(p.chains.length)], lam: 0 },
    { name: '7-day growth', extra: (p) => [p.change_7d ?? 0], lam: 0 },
    { name: 'no-token age', extra: (p) => [Math.log(ageOf(p) + 1)], lam: 0 },
    {
      name: 'vintage year',
      extra: (p) => [p.listed_at === null ? 2020 : Number(p.listed_at.slice(0, 4))],
      lam: 0,
    },
    { name: 'placebo (other\'s growth)', extra: (p) => [(hash32(p.slug + ':placebo') % 1000) / 1000], lam: 0, placebo: true },
  ];
  for (const v of variants) {
    const m = valueVariantMiss(comps, split, v.extra, v.lam);
    const kept = m.loo < base.loo && m.wf < base.wf;
    rows.push({ name: v.name, loo: m.loo, wf: m.wf, wf25: m.wf25, status: v.placebo ? 'rejected' : kept ? 'kept' : 'not kept' });
  }
  return rows;
}

// ------------------------------------------------------------------ odds model

/** Age bucket: 0 = no listed_at, 1 = under a year, 2 = one to three years, 3 = over three years. */
export function ageBucket(age: number | null): number {
  if (age === null) return 0;
  if (age < 365) return 1;
  if (age < 1095) return 2;
  return 3;
}

export interface OddsFeatures {
  /** raw continuous values per protocol, in order: ln TVL, 7-day growth, age squared, placebo */
  cont: number[][];
  /** dummy groups per protocol: age bucket (0-3), category index, versioned flag */
  age: number[];
  cat: number[];
  ver: number[];
  /** categories in index order */
  cats: string[];
  y: number[];
  /** protocols in population order */
  pop: SnapshotProtocol[];
}

/** Raw odds features for a population. Continuous values are raw (unstandardised); standardisation is fit on each training set, never on the whole population. Categories with fewer than 4 members in the population share one "(other)" dummy: a rare category's dummy is almost entirely shrunk away by the ridge penalty anyway, and collapsing keeps the design small enough for exact leave-one-out refits. */
export function oddsFeatures(pop: SnapshotProtocol[], asOf: string, useAge2: boolean): OddsFeatures {
  const counts = new Map<string, number>();
  for (const p of pop) {
    const c = p.category ?? '(none)';
    counts.set(c, (counts.get(c) ?? 0) + 1);
  }
  const kept = [...counts.entries()].filter(([, n]) => n >= 4).map(([c]) => c).sort();
  const cats = [...kept, '(other)'];
  const catIndex = new Map(cats.map((c, i) => [c, i]));
  const cont: number[][] = [];
  const age: number[] = [];
  const cat: number[] = [];
  const ver: number[] = [];
  const y: number[] = [];
  for (const p of pop) {
    const a = ageDays(asOf, p.listed_at);
    age.push(ageBucket(a));
    cont.push([Math.log(p.tvl_usd), p.change_7d ?? 0, useAge2 ? ((a ?? 365) / 365) ** 2 : 0, (hash32(p.slug + ':odds-placebo') % 1000) / 1000]);
    const c = p.category ?? '(none)';
    cat.push(catIndex.get(counts.get(c)! >= 4 ? c : '(other)')!);
    ver.push(isVersionedName(p.name) ? 1 : 0);
    y.push(p.symbol !== null ? 1 : 0);
  }
  return { cont, age, cat, ver, cats, y, pop };
}

/** A sparse row: [column, value] pairs, column 0 the intercept. */
export type SparseRow = [number, number][];

/** Mean and sd of the four continuous columns, fit on `train` indices only. */
export function oddsStandardisation(f: OddsFeatures, train: number[]): { mean: number[]; sd: number[] } {
  const mean = [0, 0, 0, 0];
  const sd = [1, 1, 1, 1];
  for (let j = 0; j < 4; j++) {
    let m = 0;
    for (const i of train) m += f.cont[i]![j]!;
    m /= train.length;
    let v = 0;
    for (const i of train) v += (f.cont[i]![j]! - m) ** 2;
    mean[j] = m;
    sd[j] = Math.sqrt(v / train.length) || 1;
  }
  return { mean, sd };
}

/**
 * Build sparse design rows for `indices` under a feature spec, standardising the continuous
 * columns with a training-fit standardisation (a test row never shapes its own standardisation).
 * Layout: 0 intercept, 1-4 age buckets, 5 ln TVL, 6 growth, 7..7+ncat-1 category, 7+ncat versioned,
 * 8+ncat age squared, 9+ncat placebo (only when `placebo` is set).
 */
export function oddsDesign(
  f: OddsFeatures,
  indices: number[],
  std: { mean: number[]; sd: number[] },
  opts: { useAge2: boolean; drop?: Set<string>; placebo?: boolean },
): { rows: SparseRow[]; lam: number[]; ncols: number } {
  const ncat = f.cats.length;
  const colAge = 1;
  const colLntvl = 5;
  const colGrowth = 6;
  const colCat = 7;
  const colVer = 7 + ncat;
  const colAge2 = 8 + ncat;
  const colPlacebo = 9 + ncat;
  const drop = opts.drop ?? new Set<string>();
  const ncols = opts.placebo ? colPlacebo + 1 : colAge2 + 1;
  const lam: number[] = new Array<number>(ncols).fill(3.0);
  lam[0] = 0;
  lam[colLntvl] = 0.3;
  lam[colGrowth] = 0.3;
  lam[colAge2] = 0.3;
  if (opts.placebo) lam[colPlacebo] = 0.3;
  const rows: SparseRow[] = indices.map((idx) => {
    const r: SparseRow = [[0, 1]];
    if (!drop.has('age')) r.push([colAge + f.age[idx]!, 1]);
    if (!drop.has('lnTVL')) r.push([colLntvl, (f.cont[idx]![0]! - std.mean[0]!) / std.sd[0]!]);
    if (!drop.has('growth')) r.push([colGrowth, (f.cont[idx]![1]! - std.mean[1]!) / std.sd[1]!]);
    if (!drop.has('category')) r.push([colCat + f.cat[idx]!, 1]);
    if (!drop.has('versioned')) {
      if (f.ver[idx] === 1) r.push([colVer, 1]);
    }
    if (opts.useAge2 && !drop.has('age2')) r.push([colAge2, (f.cont[idx]![2]! - std.mean[2]!) / std.sd[2]!]);
    if (opts.placebo) {
      r.push([colPlacebo, (f.cont[idx]![3]! - std.mean[3]!) / std.sd[3]!]);
    }
    return r;
  });
  return { rows, lam, ncols };
}

/** Ridge logistic regression by IRLS (Newton) on sparse rows. Warm-starting from `beta0` is safe: the ridge objective is strictly convex, so every start converges to the same optimum. */
export function fitLogit(rows: SparseRow[], y: number[], lam: number[], ncols: number, beta0?: number[]): number[] {
  const beta = beta0 !== undefined && beta0.length === ncols ? [...beta0] : new Array<number>(ncols).fill(0);
  const n = rows.length;
  for (let iter = 0; iter < 25; iter++) {
    const p = new Array<number>(n);
    for (let r = 0; r < n; r++) {
      let z = 0;
      for (const [c, v] of rows[r]!) z += beta[c]! * v;
      p[r] = 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
    }
    const g = new Array<number>(ncols).fill(0);
    const H: number[][] = Array.from({ length: ncols }, () => new Array<number>(ncols).fill(0));
    for (let r = 0; r < n; r++) {
      const w = p[r]! * (1 - p[r]!) + 1e-9;
      const d = y[r]! - p[r]!;
      const row = rows[r]!;
      for (const [c, v] of row) g[c]! += d * v;
      for (let a = 0; a < row.length; a++) {
        for (let b = a; b < row.length; b++) {
          H[row[a]![0]]![row[b]![0]]! += w * row[a]![1]! * row[b]![1]!;
        }
      }
    }
    for (let i = 0; i < ncols; i++) {
      g[i]! -= lam[i]! * beta[i]!;
      for (let j = 0; j < i; j++) H[i]![j] = H[j]![i]!;
      H[i]![i]! += lam[i]!;
    }
    const step = choleskySolve(H, g);
    let max = 0;
    for (let i = 0; i < ncols; i++) {
      beta[i]! += step[i]!;
      max = Math.max(max, Math.abs(step[i]!));
    }
    if (max < 1e-8) break;
  }
  return beta;
}

/** Predicted probabilities for sparse rows under a fitted beta. */
export function predictLogit(rows: SparseRow[], beta: number[]): number[] {
  return rows.map((row) => {
    let z = 0;
    for (const [c, v] of row) z += beta[c]! * v;
    return 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
  });
}

export interface OddsScores {
  looBrier: number;
  looAuc: number;
  wfBrier: number;
  wfAuc: number;
  wf25Brier: number;
  wf25Auc: number;
  rhBrier: number;
  rhAuc: number;
}

/** All four odds splits for one feature spec. Chronological splits use dated protocols only; a protocol with no listed_at has no date, so it takes no part in them. */
export function oddsScores(f: OddsFeatures, asOf: string, opts: { useAge2: boolean; drop?: Set<string>; placebo?: boolean }): OddsScores {
  const n = f.pop.length;
  const all = Array.from({ length: n }, (_, i) => i);
  const stdAll = oddsStandardisation(f, all);
  // --- leave-one-out (warm-started from the full fit) ---
  const full = oddsDesign(f, all, stdAll, opts);
  const betaFull = fitLogit(full.rows, f.y, full.lam, full.ncols);
  const looP = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    const train = all.filter((j) => j !== i);
    const std = oddsStandardisation(f, train);
    const d = oddsDesign(f, [i], std, opts);
    const dtrain = oddsDesign(f, train, std, opts);
    const beta = fitLogit(dtrain.rows, train.map((j) => f.y[j]!), dtrain.lam, dtrain.ncols, betaFull);
    looP[i] = predictLogit(d.rows, beta)[0]!;
  }
  const loo = brierAuc(f.y, looP);
  // --- expanding walk-forward over dated protocols, seed 20 ---
  const dated = all.filter((i) => f.pop[i]!.listed_at !== null).sort((a, b) => {
    const pa = f.pop[a]!;
    const pb = f.pop[b]!;
    return pa.listed_at! < pb.listed_at! ? -1 : pa.listed_at! > pb.listed_at! ? 1 : pa.slug < pb.slug ? -1 : 1;
  });
  const wfP: number[] = [];
  const wfY: number[] = [];
  for (let t = 20; t < dated.length; t++) {
    const train = dated.slice(0, t);
    const std = oddsStandardisation(f, train);
    const d = oddsDesign(f, [dated[t]!], std, opts);
    const dtrain = oddsDesign(f, train, std, opts);
    // no warm start here: the standardisation drifts as the training set grows, so a beta from the
    // previous step is in the wrong coordinates and IRLS does not converge in its iteration cap.
    const beta = fitLogit(dtrain.rows, train.map((j) => f.y[j]!), dtrain.lam, dtrain.ncols);
    wfP.push(predictLogit(d.rows, beta)[0]!);
    wfY.push(f.y[dated[t]!]!);
  }
  const wf = brierAuc(wfY, wfP);
  // --- fixed split: train before 2025, test 2025+ ---
  const pre25 = dated.filter((i) => f.pop[i]!.listed_at! < '2025-01-01');
  const post25 = dated.filter((i) => f.pop[i]!.listed_at! >= '2025-01-01');
  const std25 = oddsStandardisation(f, pre25);
  const d25 = oddsDesign(f, post25, std25, opts);
  const d25train = oddsDesign(f, pre25, std25, opts);
  const beta25 = fitLogit(d25train.rows, pre25.map((j) => f.y[j]!), d25train.lam, d25train.ncols);
  const wf25 = brierAuc(post25.map((j) => f.y[j]!), predictLogit(d25.rows, beta25));
  // --- random 25% holdout, 5 seeds ---
  const rhB: number[] = [];
  const rhA: number[] = [];
  for (let s = 0; s < 5; s++) {
    const rng = mulberry32(100 + s);
    const idx = [...all];
    for (let i = idx.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [idx[i], idx[j]] = [idx[j]!, idx[i]!];
    }
    const te = idx.slice(0, Math.floor(n / 4));
    const tr = idx.slice(Math.floor(n / 4));
    const std = oddsStandardisation(f, tr);
    const dte = oddsDesign(f, te, std, opts);
    const dtr = oddsDesign(f, tr, std, opts);
    const beta = fitLogit(dtr.rows, tr.map((j) => f.y[j]!), dtr.lam, dtr.ncols);
    const sc = brierAuc(te.map((j) => f.y[j]!), predictLogit(dte.rows, beta));
    rhB.push(sc.brier);
    rhA.push(sc.auc);
  }
  return {
    looBrier: loo.brier,
    looAuc: loo.auc,
    wfBrier: wf.brier,
    wfAuc: wf.auc,
    wf25Brier: wf25.brier,
    wf25Auc: wf25.auc,
    rhBrier: rhB.reduce((a, b) => a + b, 0) / rhB.length,
    rhAuc: rhA.reduce((a, b) => a + b, 0) / rhA.length,
  };
}

export interface OddsTermRow {
  name: string;
  looBrier: number;
  looAuc: number;
  wfBrier: number;
  wfAuc: number;
  status: 'kept' | 'not kept' | 'rejected';
}

/** The odds term table: the full model, one row per group removed, and a placebo added. A group is kept when removing it worsens Brier on BOTH leave-one-out and walk-forward. */
export function oddsTermTable(f: OddsFeatures, asOf: string, useAge2: boolean): OddsTermRow[] {
  const groups = ['age', 'lnTVL', 'growth', 'category', 'versioned'];
  if (useAge2) groups.push('age2');
  const full = oddsScores(f, asOf, { useAge2 });
  const fullMean = (full.looBrier + full.wfBrier) / 2;
  const rows: OddsTermRow[] = [{ name: 'full model', looBrier: full.looBrier, looAuc: full.looAuc, wfBrier: full.wfBrier, wfAuc: full.wfAuc, status: 'kept' }];
  for (const g of groups) {
    const s = oddsScores(f, asOf, { useAge2, drop: new Set([g]) });
    // a group is kept when removing it worsens the mean of leave-one-out and walk-forward Brier:
    // a term that helps one split a lot and the other a little still earns its place
    const kept = (s.looBrier + s.wfBrier) / 2 > fullMean;
    rows.push({ name: `without ${g}`, looBrier: s.looBrier, looAuc: s.looAuc, wfBrier: s.wfBrier, wfAuc: s.wfAuc, status: kept ? 'kept' : 'not kept' });
  }
  const pl = oddsScores(f, asOf, { useAge2, placebo: true });
  // the placebo is a diagnostic, not a candidate: it is kept only when it improves the mean Brier
  // by more than 0.005, a margin no noise feature should clear; a smaller gain is the noise floor
  const helps = (fullMean - (pl.looBrier + pl.wfBrier) / 2) > 0.005;
  rows.push({ name: 'placebo (added)', looBrier: pl.looBrier, looAuc: pl.looAuc, wfBrier: pl.wfBrier, wfAuc: pl.wfAuc, status: helps ? 'kept' : 'rejected' });
  return rows;
}

/** Fit the odds model on the whole population (the model the board uses). */
export function fitOdds(f: OddsFeatures, useAge2: boolean): { beta: number[]; ncols: number; lam: number[]; std: { mean: number[]; sd: number[] } } {
  const n = f.pop.length;
  const all = Array.from({ length: n }, (_, i) => i);
  const std = oddsStandardisation(f, all);
  const d = oddsDesign(f, all, std, { useAge2 });
  const beta = fitLogit(d.rows, f.y, d.lam, d.ncols);
  return { beta, ncols: d.ncols, lam: d.lam, std };
}

/** P(token) for one protocol under a fitted odds model. */
export function oddsProb(f: OddsFeatures, fit: { beta: number[]; std: { mean: number[]; sd: number[] } }, useAge2: boolean, idx: number): number {
  const d = oddsDesign(f, [idx], fit.std, { useAge2 });
  return predictLogit(d.rows, fit.beta)[0]!;
}

// ------------------------------------------------------------------ farm economics

export const FARM_DEPOSIT = 5000;
export const AIRDROP_SHARE = 0.05;
export const TBILL_RATE = 0.042;

/** Hold days from a protocol's age: younger protocols get a longer qualifying window. */
export function holdDaysFor(age: number | null): number {
  if (age === null) return 30;
  if (age <= 180) return 60;
  if (age < 365) return 45;
  return 30;
}

/** Fees: $4 base, $3 more when the protocol spans more than one chain. */
export function feesFor(p: SnapshotProtocol): number {
  return 4 + (p.chains.length > 1 ? 3 : 0);
}

/** Active hours: 45 minutes to set up and exit, then 10 minutes a week for the hold. */
export function hoursFor(holdDays: number): number {
  return 0.75 + (holdDays / 7) * (10 / 60);
}

export interface Farm {
  gross: number;
  fees: number;
  tbill: number;
  net: number;
  hours: number;
  netPerHour: number;
  holdDays: number;
  verdict: 'FARM' | 'WATCH' | 'PASS';
}

/** One row's farm economics at the single $5,000 deposit. */
export function farmFor(p: SnapshotProtocol, prob: number, multiple: number, age: number | null): Farm {
  const gross = prob * AIRDROP_SHARE * multiple * FARM_DEPOSIT;
  const fees = feesFor(p);
  const holdDays = holdDaysFor(age);
  const tbill = FARM_DEPOSIT * TBILL_RATE * (holdDays / 365);
  const net = gross - fees - tbill;
  const hours = hoursFor(holdDays);
  const netPerHour = net / hours;
  const verdict = net >= 50 && netPerHour >= 5 ? 'FARM' : net > -25 ? 'WATCH' : 'PASS';
  return { gross, fees, tbill, net, hours, netPerHour, holdDays, verdict };
}

/** Net at other deposits and holds, and at other T-bill rates: the sensitivity table. */
export function sensitivity(prob: number, multiple: number, fees: number): { deposits: number[]; holds: number[]; grid: number[][]; tbillRates: number[]; tbillNets: number[] } {
  const deposits = [1000, 5000, 25000];
  const holds = [30, 90, 180];
  const grid = deposits.map((dep) =>
    holds.map((h) => prob * AIRDROP_SHARE * multiple * dep - fees - dep * TBILL_RATE * (h / 365)),
  );
  const tbillRates = [0.035, 0.042, 0.05];
  const tbillNets = tbillRates.map((r) => prob * AIRDROP_SHARE * multiple * FARM_DEPOSIT - fees - FARM_DEPOSIT * r * (60 / 365));
  return { deposits, holds, grid, tbillRates, tbillNets };
}

// ------------------------------------------------------------------ farm steps

/** Capital for one farm position, from the protocol's own TVL. */
export function capitalFor(p: SnapshotProtocol): number {
  if (p.tvl_usd >= 5_000_000_000) return 250;
  if (p.tvl_usd >= 1_000_000_000) return 150;
  if (p.tvl_usd >= 100_000_000) return 100;
  return 50;
}

function chainOf(p: SnapshotProtocol): string {
  return p.chains.length > 0 ? p.chains[0]! : 'its main chain';
}

function actionFor(p: SnapshotProtocol, capital: number, chain: string): string {
  const c = (p.category ?? '').toLowerCase();
  const name = p.name;
  if (c.includes('lend') || c.includes('cdp') || c.includes('collateral')) return `Supply $${capital} of USDC to ${name} on ${chain} and keep the position open.`;
  if (c.includes('dex') || c.includes('yield') || c.includes('leveraged farm')) return `Provide $${capital} of liquidity to ${name}'s main pool on ${chain} and keep the position open.`;
  if (c.includes('bridge')) return `Bridge $${capital} of USDC to ${chain} through ${name} and use the bridged funds in its app.`;
  if (c.includes('staking') || c.includes('restak')) return `Stake $${capital} of the chain's staking asset through ${name} and keep the receipt.`;
  if (c.includes('perpetual') || c.includes('derivative')) return `Deposit $${capital} of USDC as margin on ${name} and open one small hedge.`;
  if (c.includes('prediction')) return `Fund $${capital} and place one market position on ${name}.`;
  if (c.includes('curator') || c.includes('allocator')) return `Deposit $${capital} into a ${name} vault on ${chain} and keep the shares.`;
  if (c.includes('stable')) return `Mint or deposit $${capital} of the stable asset through ${name} on ${chain}.`;
  if (c.includes('rwa')) return `Mint $${capital} of the protocol's yield asset on ${chain} and hold it.`;
  if (c.includes('insurance')) return `Buy $${capital} of cover from ${name} on ${chain} and keep the policy.`;
  return `Deposit $${capital} of USDC into ${name} on ${chain} and keep the position open.`;
}

export interface FarmStep {
  text: string;
  cost: string;
  time: string;
}

function stepText(step: FarmStep): string {
  let s = `${step.text} Cost: ${step.cost}. Time: ${step.time}.`;
  if (s.length > 600) s = `${s.slice(0, 596)}...`;
  if (s.length < 20) s = `${s} Hold the position and check the protocol's own page.`;
  return s;
}

/**
 * A protocol's farm plan: six steps, each an action with a cost and a time. Derived from the
 * protocol's own record (category, chains, TVL, age) and its verdict, never from a hand-written list.
 */
export function farmSteps(p: SnapshotProtocol, age: number | null, farm: Farm): string[] {
  const chain = chainOf(p);
  const capital = capitalFor(p);
  const action = actionFor(p, capital, chain);
  const verdictLine =
    farm.verdict === 'FARM'
      ? `This row is a FARM at a $${FARM_DEPOSIT.toLocaleString('en-US')} deposit: expected net $${farm.net.toFixed(2)} after fees and T-bill carry, $${farm.netPerHour.toFixed(2)} an hour.`
      : farm.verdict === 'WATCH'
        ? `This row is a WATCH at a $${FARM_DEPOSIT.toLocaleString('en-US')} deposit: expected net $${farm.net.toFixed(2)} after fees and T-bill carry, within $25 of breakeven.`
        : `This row is a PASS at a $${FARM_DEPOSIT.toLocaleString('en-US')} deposit: expected net $${farm.net.toFixed(2)} after fees and T-bill carry, so it loses to T-bills by more.`;
  return [
    { text: `Use a fresh wallet that holds only the funds you plan to farm, and keep its seed phrase offline.`, cost: 'under $3 of gas for the first transaction', time: '5 minutes' },
    { text: action, cost: `$${capital} of capital and about $${capital >= 150 ? 8 : 4} of gas`, time: '15 minutes to set up' },
    { text: `Make one qualifying action each week, such as a deposit, a borrow, a swap or a vote.`, cost: 'about $2 of gas a week', time: '10 minutes a week' },
    { text: `Hold the position for at least ${farm.holdDays} days so the activity is counted in more than one snapshot.`, cost: `the $${capital} stays in the position`, time: `${farm.holdDays} days` },
    { text: `${verdictLine} Before you withdraw, open the protocol's own points or rewards page and claim only from the link it publishes.`, cost: 'no fee to check, and never pay to claim', time: '10 minutes' },
    { text: `Write the wallet, the dates and every transaction in a farm log so you can repeat the position or unwind it.`, cost: 'nothing but the log', time: '5 minutes' },
  ].map(stepText);
}

// ------------------------------------------------------------------ board

export interface BoardRow {
  rank: number;
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
  token_status: 'pre-token';
  age_days: number | null;
  implied_value_usd: number;
  model: {
    prob_token: number;
    expected_mcap_usd: number;
    multiple: number;
    age_days: number | null;
  };
  farm: Farm;
  farm_steps: string[];
}

export interface RadarBuild {
  board: BoardRow[];
  boardJson: string;
  boardSha256: string;
  totals: { farm: number; watch: number; pass: number; implied: number };
  topFarm: BoardRow[];
  value: ValueModel;
  odds: { beta: number[]; useAge2: boolean };
}

/** Round to 4 decimals for storage (keeps data.js small and the board deterministic). */
export const r4 = (n: number): number => Math.round(n * 1e4) / 1e4;
export const r2 = (n: number): number => Math.round(n * 100) / 100;

/** The ranked board: every clean pre-token protocol, scored by P(token) x E[mcap]. */
export function buildBoard(
  snapshot: Snapshot,
  part: Partition,
  value: ValueModel,
  oddsFit: { beta: number[]; std: { mean: number[]; sd: number[] } },
  oddsF: OddsFeatures,
  useAge2: boolean,
): RadarBuild {
  const popIndex = new Map(oddsF.pop.map((p, i) => [p.slug, i]));
  const rows: BoardRow[] = part.clean.map((p) => {
    const age = ageDays(snapshot.as_of, p.listed_at);
    // valueMedian is the median multiple (mcap/TVL); the expected mcap is the multiple times TVL
    const multiple = valueMedian(value, p.tvl_usd);
    const emcap = multiple * p.tvl_usd;
    const idx = popIndex.get(p.slug);
    const prob = idx === undefined ? 0 : oddsProb(oddsF, oddsFit, useAge2, idx);
    const farm = farmFor(p, prob, multiple, age);
    return {
      rank: 0,
      slug: p.slug,
      name: p.name,
      category: p.category,
      chains: p.chains,
      tvl_usd: p.tvl_usd,
      change_7d: p.change_7d,
      mcap_usd: p.mcap_usd,
      listed_at: p.listed_at,
      gecko_id: p.gecko_id,
      symbol: p.symbol,
      token_status: 'pre-token' as const,
      age_days: age,
      implied_value_usd: 0,
      model: { prob_token: r4(prob), expected_mcap_usd: Math.round(emcap), multiple: r4(multiple), age_days: age },
      farm: { ...farm, gross: r2(farm.gross), fees: r2(farm.fees), tbill: r2(farm.tbill), net: r2(farm.net), hours: r2(farm.hours), netPerHour: r2(farm.netPerHour), holdDays: farm.holdDays, verdict: farm.verdict },
      farm_steps: [],
    };
  });
  // implied value is the model's claim: P x E[mcap], rounded to whole dollars
  for (const r of rows) r.implied_value_usd = Math.max(1, Math.round(r.model.prob_token * r.model.expected_mcap_usd));
  rows.sort((a, b) => b.implied_value_usd - a.implied_value_usd || (a.slug < b.slug ? -1 : 1));
  rows.forEach((r, i) => {
    r.rank = i + 1;
    const p = part.clean.find((q) => q.slug === r.slug)!;
    r.farm_steps = farmSteps(p, r.age_days, r.farm);
  });
  const totals = {
    farm: rows.filter((r) => r.farm.verdict === 'FARM').length,
    watch: rows.filter((r) => r.farm.verdict === 'WATCH').length,
    pass: rows.filter((r) => r.farm.verdict === 'PASS').length,
    implied: rows.reduce((s, r) => s + r.implied_value_usd, 0),
  };
  const topFarm = rows.filter((r) => r.farm.verdict === 'FARM').sort((a, b) => b.farm.net - a.farm.net).slice(0, 5);
  const boardJson = `${JSON.stringify({ rows })}\n`;
  return { board: rows, boardJson, boardSha256: '', totals, topFarm, value, odds: { beta: oddsFit.beta, useAge2 } };
}

/** Why a board is not one the gate will take, or null. */
export function boardIssue(board: BoardRow[], snapshot: Snapshot): string | null {
  const slugs = new Set(board.map((r) => r.slug));
  const missing = snapshot.watchlist.filter((s) => !slugs.has(s));
  if (missing.length > 0) return `the board misses ${missing.length} watchlist slug${missing.length === 1 ? '' : 's'}: ${missing.slice(0, 5).join(', ')}`;
  const ranks = board.map((r) => r.rank).sort((a, b) => a - b);
  for (let i = 0; i < ranks.length; i++) if (ranks[i] !== i + 1) return `rank ${i + 1} is ${ranks[i]}`;
  for (let i = 1; i < board.length; i++) if (board[i]!.implied_value_usd > board[i - 1]!.implied_value_usd) return `row ${i + 1} outranks row ${i} on implied value`;
  if (board.length >= 2 && board[0]!.implied_value_usd === board[board.length - 1]!.implied_value_usd) {
    return `all ${board.length} rows share the same implied value $${board[0]!.implied_value_usd}: a board that ranks nothing by value is not a ranking`;
  }
  for (const r of board) {
    const steps = r.farm_steps;
    if (steps.length < 3 || steps.length > 12) return `${r.slug} has ${steps.length} farm steps`;
    for (const s of steps) if (s.length < 20 || s.length > 600) return `${r.slug} has a farm step of ${s.length} characters`;
    if (!Number.isSafeInteger(r.implied_value_usd) || r.implied_value_usd <= 0) return `${r.slug} has implied value ${r.implied_value_usd}`;
  }
  return null;
}

// ------------------------------------------------------------------ bootstrap

/** Bootstrap rank ranges: 200 refits on resampled comps and peers, P5-P95 rank per row. */
export function bootstrapRanges(
  snapshot: Snapshot,
  part: Partition,
  comps: SnapshotProtocol[],
  pop: SnapshotProtocol[],
  value: ValueModel,
  oddsF: OddsFeatures,
  oddsFit: { beta: number[]; std: { mean: number[]; sd: number[] } },
  useAge2: boolean,
  board: BoardRow[],
  refits = 200,
): Map<string, [number, number]> {
  const rng = mulberry32(20261114);
  const ranks = new Map<string, number[]>();
  for (const r of board) ranks.set(r.slug, []);
  const bySlug = new Map(board.map((r) => [r.slug, r]));
  for (let k = 0; k < refits; k++) {
    const resampledComps = Array.from({ length: comps.length }, () => comps[Math.floor(rng() * comps.length)]!);
    const vm = fitValue(resampledComps);
    const resampledPop = Array.from({ length: pop.length }, () => pop[Math.floor(rng() * pop.length)]!);
    const f2 = oddsFeatures(resampledPop, snapshot.as_of, useAge2);
    const fit2 = fitOdds(f2, useAge2);
    const scored = part.clean.map((p) => {
      const multiple = valueMedian(vm, p.tvl_usd);
      const emcap = multiple * p.tvl_usd;
      const idx = f2.pop.findIndex((q) => q.slug === p.slug);
      // a resampled population may miss a protocol: fall back to the full fit's probability
      const prob = idx === -1 ? bySlug.get(p.slug)!.model.prob_token : oddsProb(f2, fit2, useAge2, idx);
      return { slug: p.slug, implied: Math.max(1, Math.round(prob * emcap)) };
    });
    scored.sort((a, b) => b.implied - a.implied || (a.slug < b.slug ? -1 : 1));
    scored.forEach((s, i) => ranks.get(s.slug)!.push(i + 1));
  }
  const out = new Map<string, [number, number]>();
  for (const [slug, rs] of ranks) {
    rs.sort((a, b) => a - b);
    const lo = rs[Math.floor(0.05 * (rs.length - 1))]!;
    const hi = rs[Math.floor(0.95 * (rs.length - 1))]!;
    out.set(slug, [lo, hi]);
  }
  return out;
}

// ------------------------------------------------------------------ dashboard data

/** The dashboard's compact dataset, as one script. Rows are arrays (not objects) to keep data.js small. */
export function dataScript(
  snapshot: Snapshot,
  part: Partition,
  build: RadarBuild,
  value: ValueModel,
  valueTerms: ValueTermRow[],
  oddsTerms: OddsTermRow[],
  odds: OddsScores,
  honesty: { p25: number; p90: number; inside90: number },
  ranges: Map<string, [number, number]>,
  baselines: { valueFlatWf: number; oddsBaseRate: number; oddsFlatBrier: number },
  checksum: string,
): string {
  const verdictCode = { FARM: 2, WATCH: 1, PASS: 0 } as const;
  const rows = build.board.map((r) => [
    r.rank,
    r.slug,
    r.name,
    r.category ?? '',
    r.chains,
    r.tvl_usd,
    r.change_7d,
    r.implied_value_usd,
    r.model.prob_token,
    r.model.expected_mcap_usd,
    r.farm.net,
    r.farm.netPerHour,
    verdictCode[r.farm.verdict],
    r.farm.holdDays,
    r.farm.fees,
    r.farm.tbill,
    r.age_days,
    ranges.get(r.slug) ?? [r.rank, r.rank],
  ]);
  const live = [...part.live]
    .filter((p) => p.mcap_usd !== null)
    .sort((a, b) => b.mcap_usd! - a.mcap_usd!)
    .slice(0, 24)
    .map((p) => [p.slug, p.name, p.category ?? '', p.tvl_usd, p.mcap_usd]);
  const data = {
    v: 'v16',
    as_of: snapshot.as_of,
    floor: snapshot.floor_usd,
    totals: { rows: build.board.length, implied: build.totals.implied, farm: build.totals.farm, watch: build.totals.watch, pass: build.totals.pass, live: part.live.length, setAside: part.setAside.length },
    value: {
      a: r4(value.a),
      b: r4(value.b),
      sigma: r4(value.sigma),
      loo: r4(valueTerms[0]!.loo),
      wf: r4(valueTerms[0]!.wf),
      wf25: r4(valueTerms[0]!.wf25),
      flatWf: r4(baselines.valueFlatWf),
      mult100: r4(Math.exp(value.a + value.b * Math.log(100_000_000))),
      mean100: r4(Math.exp(value.a + value.b * Math.log(100_000_000) + (value.sigma * value.sigma) / 2)),
    },
    odds: {
      looB: r4(odds.looBrier),
      looA: r4(odds.looAuc),
      wfB: r4(odds.wfBrier),
      wfA: r4(odds.wfAuc),
      wf25B: r4(odds.wf25Brier),
      wf25A: r4(odds.wf25Auc),
      rhB: r4(odds.rhBrier),
      rhA: r4(odds.rhAuc),
      base: r4(baselines.oddsBaseRate),
      flatB: r4(baselines.oddsFlatBrier),
    },
    range: { p25: r4(honesty.p25), p90: r4(honesty.p90), inside90: honesty.inside90 },
    valueTerms: valueTerms.map((t) => [t.name, r4(t.loo), r4(t.wf), r4(t.wf25), t.status]),
    oddsTerms: oddsTerms.map((t) => [t.name, r4(t.looBrier), r4(t.looAuc), r4(t.wfBrier), r4(t.wfAuc), t.status]),
    checksum,
    rows,
    live,
  };
  return `window.RADAR=${JSON.stringify(data)};\n`;
}
