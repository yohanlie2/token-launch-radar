// Value model for token-radar-01.
//
// Everything here is derived from the sealed snapshot's own figures; no
// protocol is scored from a hand-kept list of names.
//
//   implied market cap  = exp(a + b * ln TVL), the size curve fitted on the
//                         128 priced peers (live-token protocols with a
//                         market cap), OLS on log-log with Huber reweighting.
//   token odds          = P(a protocol of this size and age records a token),
//                         logistic regression on all 758 protocols.
//   implied value       = implied market cap x token odds.
//   range               = implied value x exp(residual p25 / p75).
//   farm verdict        = pro-rata farm economics from lib/plan.ts.
//
// Both fits are validated held-out twice (split by a hash of the slug, each
// half fitted and tested on the other), and candidate terms are kept only
// when they improve the held-out score on BOTH halves. Rank ranges come
// from a 200-resample bootstrap of the priced peers with a fixed seed.

import { buildPlan, farmVerdict, planGasUsd, planHours } from './plan.ts';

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

export function parseSnapshot(text: string): Snapshot {
  const raw = JSON.parse(text) as Snapshot;
  if (!Array.isArray(raw.protocols) || !Array.isArray(raw.watchlist)) {
    throw new Error('snapshot: protocols and watchlist must be arrays');
  }
  return raw;
}

export const hasToken = (p: SnapshotProtocol): boolean =>
  p.gecko_id !== null || p.symbol !== null;

/** The watchlist's own exclusion rule, from the snapshot README. */
const EXCLUDED_CATEGORIES = new Set([
  'Bridge',
  'Canonical Bridge',
  'Liquid Staking',
  'Liquid Restaking',
  'Restaked BTC',
  'CEX',
]);
const EXCHANGE_PREFIXES = [
  'Binance',
  'Coinbase',
  'Bybit',
  'Kraken',
  'Bitget',
  'OKX',
  'Bitfinex',
  'Gemini',
];
const VERSION_SUFFIX = /\s(V\d+(\.\d+)?|v\d+(\.\d+)?|\d+\.\d+)$/;
const WRAPPED_WORD = /\b(wrapped|staked|staking)\b/i;

/** Why a pre-token protocol is set aside, or null when it ranks. */
export function exclusionReason(p: SnapshotProtocol): string | null {
  if (p.category !== null && EXCLUDED_CATEGORIES.has(p.category)) {
    return p.category;
  }
  if (VERSION_SUFFIX.test(p.name)) return 'versioned name';
  if (WRAPPED_WORD.test(p.name)) return 'wrapped/staked name';
  if (EXCHANGE_PREFIXES.some((e) => p.name.startsWith(e))) {
    return 'exchange product';
  }
  return null;
}

/** Deterministic split key: 0 or 1 from a hash of the slug. */
function splitHalf(slug: string): 0 | 1 {
  let h = 2166136261;
  for (let i = 0; i < slug.length; i++) {
    h ^= slug.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return (h >>> 0) % 2 === 0 ? 0 : 1;
}

/** Seeded PRNG (mulberry32) so the bootstrap is identical every run. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export interface SizeCurve {
  a: number;
  b: number;
  /** Residual quantiles of log(mcap) around the curve, p25 and p75. */
  q25: number;
  q75: number;
  /** Median absolute log error on the fit's own peers. */
  mae: number;
}

/** OLS log-log fit with two Huber reweighting passes. */
export function fitSizeCurve(
  peers: SnapshotProtocol[],
): SizeCurve {
  const pts = peers.map((p) => [Math.log(p.tvl_usd), Math.log(p.mcap_usd!)] as const);
  let weights = pts.map(() => 1);
  let a = 0;
  let b = 0;
  for (let pass = 0; pass < 3; pass++) {
    let sw = 0;
    let sx = 0;
    let sy = 0;
    let sxx = 0;
    let sxy = 0;
    for (let i = 0; i < pts.length; i++) {
      const [x, y] = pts[i]!;
      const w = weights[i]!;
      sw += w;
      sx += w * x;
      sy += w * y;
      sxx += w * x * x;
      sxy += w * x * y;
    }
    b = (sw * sxy - sx * sy) / (sw * sxx - sx * sx);
    a = (sy - b * sx) / sw;
    if (pass === 2) break;
    const res = pts.map(([x, y]) => y - (a + b * x));
    const sorted = [...res].sort((x, y) => x - y);
    const mad =
      1.4826 * Math.abs(sorted[Math.floor(sorted.length / 2)]!);
    const k = 1.345 * Math.max(mad, 0.1);
    weights = res.map((r) => Math.min(1, k / Math.max(Math.abs(r), 1e-9)));
  }
  const res = pts
    .map(([x, y]) => y - (a + b * x))
    .sort((x, y) => x - y);
  const q = (p: number) => res[Math.min(res.length - 1, Math.floor(res.length * p))]!;
  const mae =
    res.reduce((t, r) => t + Math.abs(r), 0) / Math.max(res.length, 1);
  return { a, b, q25: q(0.25), q75: q(0.75), mae };
}

export interface LogisticModel {
  weights: number[];
  /** Feature names, in the same order as weights. */
  features: string[];
}

/** Feature vector for the token-odds model. Extra features are appended. */
function oddsFeatures(
  p: SnapshotProtocol,
  medianAge: number,
  extra: string[],
): number[] {
  const age = p.listed_at
    ? (Date.parse('2026-11-14') - Date.parse(p.listed_at)) / 86400000 / 365.25
    : medianAge;
  const base = [1, Math.log(p.tvl_usd), age];
  for (const e of extra) {
    if (e === 'change_7d') base.push(p.change_7d ?? 0);
    else if (e === 'log_chains') base.push(Math.log(Math.max(p.chains.length, 1)));
    else base.push(0);
  }
  return base;
}

function sigmoid(z: number): number {
  return z >= 0
    ? 1 / (1 + Math.exp(-z))
    : Math.exp(z) / (1 + Math.exp(z));
}

/** Logistic regression by IRLS (25 steps, tiny ridge for stability). */
export function fitLogistic(
  rows: SnapshotProtocol[],
  medianAge: number,
  extra: string[],
): LogisticModel {
  const X = rows.map((p) => oddsFeatures(p, medianAge, extra));
  const y = rows.map((p) => (hasToken(p) ? 1 : 0));
  const d = X[0]!.length;
  let w = new Array<number>(d).fill(0);
  w[0] = -1.5;
  for (let it = 0; it < 25; it++) {
    const g = new Array<number>(d).fill(0);
    const H: number[][] = Array.from({ length: d }, () =>
      new Array<number>(d).fill(0),
    );
    for (let i = 0; i < X.length; i++) {
      const x = X[i]!;
      const z = x.reduce((t, v, j) => t + v * w[j]!, 0);
      const pr = sigmoid(z);
      const r = y[i]! - pr;
      const s = pr * (1 - pr);
      for (let j = 0; j < d; j++) {
        g[j] += x[j]! * r;
        for (let k = 0; k < d; k++) H[j]![k] += x[j]! * x[k]! * s;
      }
    }
    for (let j = 0; j < d; j++) H[j]![j] += 1e-6;
    // Solve H dw = g by Gaussian elimination.
    const M = H.map((row, i) => [...row, g[i]!]);
    for (let c = 0; c < d; c++) {
      let piv = c;
      for (let r = c + 1; r < d; r++) {
        if (Math.abs(M[r]![c]) > Math.abs(M[piv]![c])) piv = r;
      }
      [M[c], M[piv]] = [M[piv]!, M[c]!];
      for (let r = 0; r < d; r++) {
        if (r === c) continue;
        const f = M[r]![c] / M[c]![c];
        for (let k = c; k <= d; k++) M[r]![k] -= f * M[c]![k];
      }
    }
    const dw = M.map((row, i) => row[d]! / row[i]!);
    let maxStep = 0;
    for (let j = 0; j < d; j++) {
      w[j] += dw[j]!;
      maxStep = Math.max(maxStep, Math.abs(dw[j]!));
    }
    if (maxStep < 1e-9) break;
  }
  return { weights: w, features: ['1', 'log_tvl', 'age_years', ...extra] };
}

function predictOdds(
  model: LogisticModel,
  p: SnapshotProtocol,
  medianAge: number,
): number {
  const extra = model.features.slice(3);
  const x = oddsFeatures(p, medianAge, extra);
  const z = x.reduce((t, v, j) => t + v * model.weights[j]!, 0);
  return sigmoid(z);
}

/** Rank-based AUC for a scored held-out set. */
function auc(scores: number[], labels: number[]): number {
  const order = scores.map((s, i) => [s, labels[i]!] as const).sort((a, b) => a[0] - b[0]);
  let rankSum = 0;
  let nPos = 0;
  let nNeg = 0;
  for (let i = 0; i < order.length; i++) {
    if (order[i]![1] === 1) {
      rankSum += i + 1;
      nPos++;
    } else nNeg++;
  }
  if (nPos === 0 || nNeg === 0) return 0.5;
  return (rankSum - (nPos * (nPos + 1)) / 2) / (nPos * nNeg);
}

function brier(scores: number[], labels: number[]): number {
  return (
    scores.reduce((t, s, i) => t + (s - labels[i]!) ** 2, 0) / scores.length
  );
}

function logLoss(scores: number[], labels: number[]): number {
  return (
    scores.reduce((t, s, i) => {
      const p = Math.min(0.999999, Math.max(0.000001, s));
      return t - (labels[i]! === 1 ? Math.log(p) : Math.log(1 - p));
    }, 0) / scores.length
  );
}

export interface Validation {
  sizeHeldOut: {
    medianAbsLogErr: [number, number];
    inBandShare: [number, number];
  };
  oddsHeldOut: { auc: [number, number]; brier: [number, number] };
  keptTerms: string[];
  droppedTerms: string[];
}

export interface BoardRow {
  slug: string;
  name: string;
  rank: number;
  implied_value_usd: number;
  farm_steps: string[];
}

export interface RadarRow extends BoardRow {
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  age_years: number | null;
  token_odds: number;
  implied_mcap_usd: number;
  value_lo_usd: number;
  value_hi_usd: number;
  rank_lo: number;
  rank_hi: number;
  verdict: string;
  expected_usd: number;
  net_usd: number;
  net_per_hour: number;
  gas_usd: number;
  hours: number;
}

export interface Radar {
  rows: RadarRow[];
  watchlistSize: number;
  rankedSize: number;
  liveSize: number;
  asideSize: number;
  asideReasons: Record<string, number>;
  peers: SnapshotProtocol[];
  sizeCurve: SizeCurve;
  oddsModel: LogisticModel;
  validation: Validation;
  verdictCounts: Record<string, number>;
  asOf: string;
}

export function buildRadar(snapshot: Snapshot): Radar {
  const protocols = snapshot.protocols;
  const watchlist = new Set(snapshot.watchlist);
  const ranked = protocols.filter((p) => !hasToken(p) && !exclusionReason(p));
  const live = protocols.filter(hasToken);
  const aside = protocols.filter((p) => !hasToken(p) && exclusionReason(p) !== null);
  const asideReasons: Record<string, number> = {};
  for (const p of aside) {
    const r = exclusionReason(p)!;
    asideReasons[r] = (asideReasons[r] ?? 0) + 1;
  }
  const peers = live.filter((p) => p.mcap_usd !== null && p.mcap_usd > 0 && p.tvl_usd > 0);

  const knownAges = protocols
    .filter((p) => p.listed_at)
    .map((p) => (Date.parse('2026-11-14') - Date.parse(p.listed_at!)) / 86400000 / 365.25)
    .sort((a, b) => a - b);
  const medianAge = knownAges[Math.floor(knownAges.length / 2)]!;

  // --- Term selection: keep a candidate only if it helps on BOTH halves.
  const keptTerms: string[] = [];
  const droppedTerms: string[] = [];
  const halves: [SnapshotProtocol[], SnapshotProtocol[]] = [
    protocols.filter((p) => splitHalf(p.slug) === 0),
    protocols.filter((p) => splitHalf(p.slug) === 1),
  ];
  for (const term of ['change_7d', 'log_chains']) {
    const losses: [number, number] = [0, 0];
    const baseLosses: [number, number] = [0, 0];
    for (let h = 0 as 0 | 1; h < 2; h = (h + 1) as 0 | 1) {
      const train = halves[h]!;
      const test = halves[1 - h]!;
      const base = fitLogistic(train, medianAge, []);
      const withTerm = fitLogistic(train, medianAge, [term]);
      baseLosses[h] = logLoss(
        test.map((p) => predictOdds(base, p, medianAge)),
        test.map((p) => (hasToken(p) ? 1 : 0)),
      );
      losses[h] = logLoss(
        test.map((p) => predictOdds(withTerm, p, medianAge)),
        test.map((p) => (hasToken(p) ? 1 : 0)),
      );
    }
    if (losses[0] < baseLosses[0] && losses[1] < baseLosses[1]) keptTerms.push(term);
    else droppedTerms.push(term);
  }
  // Size curve: does age help the multiple?
  const peerHalves: [SnapshotProtocol[], SnapshotProtocol[]] = [
    peers.filter((p) => splitHalf(p.slug) === 0),
    peers.filter((p) => splitHalf(p.slug) === 1),
  ];
  let ageHelps = true;
  for (let h = 0 as 0 | 1; h < 2; h = (h + 1) as 0 | 1) {
    const train = peerHalves[h]!;
    const test = peerHalves[1 - h]!;
    const curve = fitSizeCurve(train);
    const err = (p: SnapshotProtocol) =>
      Math.abs(Math.log(p.mcap_usd!) - (curve.a + curve.b * Math.log(p.tvl_usd)));
    const baseMed = median(test.map(err));
    // Age-adjusted: residual regressed on age (one extra coefficient).
    const res = train.map((p) => ({
      age: p.listed_at
        ? (Date.parse('2026-11-14') - Date.parse(p.listed_at)) / 86400000 / 365.25
        : medianAge,
      r: Math.log(p.mcap_usd!) - (curve.a + curve.b * Math.log(p.tvl_usd)),
    }));
    const meanAge = res.reduce((t, x) => t + x.age, 0) / res.length;
    const meanR = res.reduce((t, x) => t + x.r, 0) / res.length;
    const cov = res.reduce((t, x) => t + (x.age - meanAge) * (x.r - meanR), 0);
    const varAge = res.reduce((t, x) => t + (x.age - meanAge) ** 2, 0);
    const slope = varAge === 0 ? 0 : cov / varAge;
    const adjMed = median(
      test.map((p) => {
        const age = p.listed_at
          ? (Date.parse('2026-11-14') - Date.parse(p.listed_at)) / 86400000 / 365.25
          : medianAge;
        return Math.abs(
          Math.log(p.mcap_usd!) -
            (curve.a + curve.b * Math.log(p.tvl_usd) + slope * (age - meanAge)),
        );
      }),
    );
    if (adjMed >= baseMed) ageHelps = false;
  }
  if (ageHelps) keptTerms.push('age_in_size_curve');
  else droppedTerms.push('age_in_size_curve');

  // --- Final fits on all data.
  const sizeCurve = fitSizeCurve(peers);
  const oddsModel = fitLogistic(protocols, medianAge, keptTerms.filter((t) => t !== 'age_in_size_curve'));

  // --- Held-out validation numbers for the cover.
  const sizeHeldOut = { medianAbsLogErr: [0, 0] as [number, number], inBandShare: [0, 0] as [number, number] };
  const oddsHeldOut = { auc: [0, 0] as [number, number], brier: [0, 0] as [number, number] };
  for (let h = 0 as 0 | 1; h < 2; h = (h + 1) as 0 | 1) {
    const trainPeers = peerHalves[h]!;
    const testPeers = peerHalves[1 - h]!;
    const curve = fitSizeCurve(trainPeers);
    const errs = testPeers.map((p) =>
      Math.abs(Math.log(p.mcap_usd!) - (curve.a + curve.b * Math.log(p.tvl_usd))),
    );
    sizeHeldOut.medianAbsLogErr[h] = median(errs);
    const inBand = testPeers.filter((p) => {
      const pred = curve.a + curve.b * Math.log(p.tvl_usd);
      const y = Math.log(p.mcap_usd!);
      return y >= pred + curve.q25 && y <= pred + curve.q75;
    }).length;
    sizeHeldOut.inBandShare[h] = testPeers.length === 0 ? 0 : inBand / testPeers.length;
    const trainOdds = halves[h]!;
    const testOdds = halves[1 - h]!;
    const model = fitLogistic(trainOdds, medianAge, oddsModel.features.slice(3));
    const scores = testOdds.map((p) => predictOdds(model, p, medianAge));
    const labels = testOdds.map((p) => (hasToken(p) ? 1 : 0));
    oddsHeldOut.auc[h] = auc(scores, labels);
    oddsHeldOut.brier[h] = brier(scores, labels);
  }

  // --- Score every ranked protocol.
  const scored = ranked.map((p) => {
    const mcap = Math.exp(sizeCurve.a + sizeCurve.b * Math.log(p.tvl_usd));
    const rawOdds = predictOdds(oddsModel, p, medianAge);
    const odds = Math.min(0.9, Math.max(0.05, rawOdds));
    const iv = Math.max(1, Math.round(mcap * odds));
    const lo = Math.max(1, Math.round(iv * Math.exp(sizeCurve.q25)));
    const hi = Math.max(lo, Math.round(iv * Math.exp(sizeCurve.q75)));
    const age = p.listed_at
      ? (Date.parse('2026-11-14') - Date.parse(p.listed_at)) / 86400000 / 365.25
      : null;
    const steps = buildPlan(p.name, p.category, p.chains);
    const gas = planGasUsd(steps, p.chains);
    const hours = planHours(steps);
    const farm = farmVerdict(iv, p.tvl_usd, gas, hours);
    return { p, mcap, odds, iv, lo, hi, age, steps, gas, hours, farm };
  });
  scored.sort((x, y) => y.iv - x.iv || y.p.tvl_usd - x.p.tvl_usd || (x.p.slug < y.p.slug ? -1 : 1));

  // --- Bootstrap rank ranges (fixed seed, peers resampled with replacement).
  const rng = mulberry32(20261114);
  const rankSamples: number[][] = scored.map(() => []);
  const RESAMPLES = 200;
  for (let r = 0; r < RESAMPLES; r++) {
    const sample: SnapshotProtocol[] = [];
    for (let i = 0; i < peers.length; i++) {
      sample.push(peers[Math.floor(rng() * peers.length)]!);
    }
    const curve = fitSizeCurve(sample);
    const ivs = scored.map((s, i) => ({
      i,
      iv: Math.exp(curve.a + curve.b * Math.log(s.p.tvl_usd)) * s.odds,
    }));
    ivs.sort((x, y) => y.iv - x.iv);
    ivs.forEach((entry, pos) => {
      rankSamples[entry.i]!.push(pos + 1);
    });
  }
  const quantile = (arr: number[], q: number) => {
    const s = [...arr].sort((a, b) => a - b);
    return s[Math.min(s.length - 1, Math.floor(s.length * q))]!;
  };

  const rows: RadarRow[] = scored.map((s, i) => ({
    slug: s.p.slug,
    name: s.p.name,
    rank: i + 1,
    implied_value_usd: s.iv,
    farm_steps: s.steps.map((st) => st.text),
    category: s.p.category,
    chains: s.p.chains,
    tvl_usd: s.p.tvl_usd,
    change_7d: s.p.change_7d,
    age_years: s.age,
    token_odds: s.odds,
    implied_mcap_usd: Math.round(s.mcap),
    value_lo_usd: s.lo,
    value_hi_usd: s.hi,
    rank_lo: quantile(rankSamples[i]!, 0.1),
    rank_hi: quantile(rankSamples[i]!, 0.9),
    verdict: s.farm.verdict,
    expected_usd: Math.round(s.farm.expectedUsd),
    net_usd: Math.round(s.farm.netUsd),
    net_per_hour: Math.round(s.farm.netPerHour * 100) / 100,
    gas_usd: Math.round(s.gas * 100) / 100,
    hours: Math.round(s.hours * 100) / 100,
  }));

  const verdictCounts: Record<string, number> = {};
  for (const row of rows) {
    verdictCounts[row.verdict] = (verdictCounts[row.verdict] ?? 0) + 1;
  }

  return {
    rows,
    watchlistSize: snapshot.watchlist.length,
    rankedSize: ranked.length,
    liveSize: live.length,
    asideSize: aside.length,
    asideReasons,
    peers,
    sizeCurve,
    oddsModel,
    validation: {
      sizeHeldOut,
      oddsHeldOut,
      keptTerms,
      droppedTerms,
    },
    verdictCounts,
    asOf: snapshot.as_of,
  };
}

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const s = [...values].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)]!;
}

/** The gate's own shape, checked before anything is written. */
export function boardIssue(rows: RadarRow[], snapshot: Snapshot): string | null {
  if (rows.length < 100 || rows.length > 4000) {
    return `board holds ${rows.length} rows, the gate wants 100 to 4000`;
  }
  const slugs = new Set(snapshot.protocols.map((p) => p.slug));
  const seen = new Set<string>();
  let prev = Number.POSITIVE_INFINITY;
  for (let i = 0; i < rows.length; i++) {
    const row = rows[i]!;
    if (!slugs.has(row.slug)) return `row ${i + 1} names ${row.slug}, not in the snapshot`;
    if (seen.has(row.slug)) return `slug ${row.slug} appears twice`;
    seen.add(row.slug);
    if (!row.name) return `row ${i + 1} has no name`;
    if (row.rank !== i + 1) return `row ${i + 1} carries rank ${row.rank}, not ${i + 1}`;
    if (!Number.isInteger(row.implied_value_usd) || row.implied_value_usd <= 0) {
      return `row ${i + 1} has a bad implied value`;
    }
    if (row.implied_value_usd > prev) {
      return `row ${i + 1} is worth more than the row above it`;
    }
    prev = row.implied_value_usd;
    if (row.farm_steps.length < 3 || row.farm_steps.length > 12) {
      return `row ${i + 1} has ${row.farm_steps.length} farm steps, the gate wants 3 to 12`;
    }
    for (const step of row.farm_steps) {
      const t = step.trim();
      if (t.length < 20 || t.length > 600) {
        return `row ${i + 1} has a farm step of ${t.length} characters, the gate wants 20 to 600`;
      }
    }
  }
  for (const slug of snapshot.watchlist) {
    if (!seen.has(slug)) return `watchlist protocol ${slug} is missing from the board`;
  }
  const values = new Set(rows.map((r) => r.implied_value_usd));
  if (rows.length > 1 && values.size === 1) {
    return 'every row carries the same implied value, which is not a ranking';
  }
  return null;
}

/** Compact dashboard payload: one array per row, one-letter keys in meta.
 * data.js sits beside the page in /output (not inside dashboard/), so it is
 * not part of the dossier's 64 KB source text: the full farm steps ride
 * along, and the page renders exactly the strings board.json carries. */
export function dataScript(radar: Radar, boardSha256: string): string {
  const VERDICT_IDX: Record<string, number> = { 'Farm now': 0, Marginal: 1, Skip: 2 };
  const rows = radar.rows.map((r) => [
    r.slug,
    r.name,
    r.category ?? '',
    r.chains.join(','),
    r.tvl_usd,
    r.change_7d === null ? null : Math.round(r.change_7d * 10) / 10,
    r.age_years === null ? null : Math.round(r.age_years * 10) / 10,
    Math.round(r.token_odds * 100) / 100,
    r.implied_mcap_usd,
    r.implied_value_usd,
    r.value_lo_usd,
    r.value_hi_usd,
    r.rank_lo,
    r.rank_hi,
    VERDICT_IDX[r.verdict] ?? 1,
    r.expected_usd,
    r.net_usd,
    r.net_per_hour,
    r.gas_usd,
    r.hours,
    r.farm_steps,
  ]);
  const peers = radar.peers
    .map((p) => [p.tvl_usd, p.mcap_usd, p.slug])
    .sort((a, b) => (a[0] as number) - (b[0] as number));
  const payload = {
    meta: {
      asOf: radar.asOf,
      boardSha256,
      ranked: radar.rankedSize,
      live: radar.liveSize,
      aside: radar.asideSize,
      asideReasons: radar.asideReasons,
      watchlist: radar.watchlistSize,
      sizeCurve: {
        a: Math.round(radar.sizeCurve.a * 1000) / 1000,
        b: Math.round(radar.sizeCurve.b * 1000) / 1000,
        mae: Math.round(radar.sizeCurve.mae * 1000) / 1000,
        q25: Math.round(radar.sizeCurve.q25 * 1000) / 1000,
        q75: Math.round(radar.sizeCurve.q75 * 1000) / 1000,
        peers: radar.peers.length,
      },
      oddsWeights: radar.oddsModel.weights.map((w) => Math.round(w * 1000) / 1000),
      oddsFeatures: radar.oddsModel.features,
      validation: radar.validation,
      verdicts: radar.verdictCounts,
    },
    rows,
    peers,
  };
  return `window.RADAR=${JSON.stringify(payload)};\n`;
}
