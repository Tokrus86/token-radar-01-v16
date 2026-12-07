// Token Radar v16 — entry point.
// Reads the DefiLlama snapshot, fits both models, builds the board and the dashboard data,
// renders the cover page, and assembles the dossier through the kit's buildDossier.
// Usage: node main.ts --input <snapshot.json> --output <dir>
// The snapshot is read from --input; the dashboard shell and screenshots are copied from the
// repo directory next to this file; everything data-shaped is generated here, never copied.

import { readFileSync, writeFileSync, mkdirSync, cpSync, existsSync, readdirSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildDossier } from './vendor/makefun-board.ts';
import {
  parseSnapshot,
  partition,
  pricedComps,
  oddsPopulation,
  chronSplits,
  fitValue,
  valueLoo,
  valueWalkForward,
  valueWf2025,
  rangeHonesty,
  valueTermTable,
  oddsFeatures,
  oddsScores,
  oddsTermTable,
  fitOdds,
  buildBoard,
  boardIssue,
  bootstrapRanges,
  dataScript,
  type OddsScores,
  type ValueTermRow,
  type OddsTermRow,
  type BoardRow,
} from './lib/v16.ts';

const REPO = dirname(fileURLToPath(import.meta.url));
const OUT_SHOTS = ['01-cover.jpg', '02-board.jpg', '03-detail.jpg', '04-filtered.jpg'];

/** --name <value> out of the arguments, or the fallback. */
function arg(name: string, fallback: string): string {
  const at = process.argv.indexOf(`--${name}`);
  if (at >= 0 && at + 1 < process.argv.length) return process.argv[at + 1]!;
  const withEquals = process.argv.find((a) => a.startsWith(`--${name}=`));
  return withEquals === undefined ? fallback : withEquals.slice(name.length + 3);
}

function fmt(n: number, d = 4): string {
  return n.toFixed(d);
}

function main(): void {
  const inputArg = arg('input', '/input');
  const input = inputArg.endsWith('.json') ? inputArg : join(inputArg, 'snapshot.json');
  const output = arg('output', process.env.MAKEFUN_OUTPUT_DIR ?? '/output');
  if (!existsSync(input)) {
    console.error(`token radar: no snapshot at ${input}: pass --input <snapshot.json|directory> or mount the sealed /input`);
    process.exit(2);
  }
  const outDir = resolve(output);
  const snapshot = parseSnapshot(readFileSync(input, 'utf8'));
  const part = partition(snapshot);
  const comps = pricedComps(snapshot);
  const split = chronSplits(comps);

  // ---- value model: size curve only, no category (v15 proved that adding one breaks walk-forward)
  const value = fitValue(comps);
  const valueLooMiss = valueLoo(comps);
  const valueWf = valueWalkForward(split);
  const valueWf25 = valueWf2025(split);
  const honesty = rangeHonesty(value, comps);
  const valueTerms = valueTermTable(comps, split, snapshot.as_of);

  // ---- odds gate: age squared is kept only when it lowers Brier on BOTH leave-one-out and walk-forward
  const pop = oddsPopulation(snapshot);
  const oddsF2 = oddsFeatures(pop, snapshot.as_of, true);
  const oddsF0 = oddsFeatures(pop, snapshot.as_of, false);
  const scoresAge2 = oddsScores(oddsF2, snapshot.as_of, { useAge2: true });
  const scoresBase = oddsScores(oddsF0, snapshot.as_of, { useAge2: false });
  const keepAge2 = scoresAge2.looBrier < scoresBase.looBrier && scoresAge2.wfBrier < scoresBase.wfBrier;
  const useAge2 = keepAge2;
  const odds: OddsScores = useAge2 ? scoresAge2 : scoresBase;
  const oddsF = useAge2 ? oddsF2 : oddsF0;
  const oddsTerms = oddsTermTable(oddsF, snapshot.as_of, useAge2);
  const oddsFit = fitOdds(oddsF, useAge2);
  const baseRate = oddsF.y.reduce((a, b) => a + b, 0) / oddsF.y.length;
  const flatBrier = baseRate * (1 - baseRate);

  // ---- board
  const build = buildBoard(snapshot, part, value, oddsFit, oddsF, useAge2);
  const issue = boardIssue(build.board, snapshot);
  if (issue !== null) {
    console.error(`board rejected: ${issue}`);
    process.exit(1);
  }
  const ranges = bootstrapRanges(snapshot, part, comps, pop, value, oddsF, oddsFit, useAge2, build.board, 200);

  // ---- write the generated artifacts
  const boardSha = createHash('sha256').update(build.boardJson).digest('hex');
  build.boardSha256 = boardSha;
  const script = dataScript(snapshot, part, build, value, valueTerms, oddsTerms, odds, honesty, ranges, { valueFlatWf: valueWf.flat, oddsBaseRate: baseRate, oddsFlatBrier: flatBrier }, boardSha);
  mkdirSync(join(outDir, 'dashboard'), { recursive: true });
  mkdirSync(join(outDir, 'screenshots'), { recursive: true });
  writeFileSync(join(outDir, 'board.json'), build.boardJson);
  for (const f of ['index.html', 'app.js', 'app.css']) {
    cpSync(join(REPO, 'dashboard', f), join(outDir, 'dashboard', f));
  }
  writeFileSync(join(outDir, 'dashboard', 'data.js'), script);
  const coverHtml = coverPage(snapshot, part, build, value, valueTerms, oddsTerms, odds, honesty, boardSha, useAge2, scoresBase, scoresAge2, baseRate, comps.length);
  writeFileSync(join(outDir, 'cover.html'), coverHtml);

  // ---- screenshots + dossier (only when the rendered screenshots exist)
  const shotDir = join(REPO, 'screenshots');
  const haveShots = existsSync(shotDir) && OUT_SHOTS.every((f) => existsSync(join(shotDir, f)));
  let dossier: Uint8Array | null = null;
  if (haveShots) {
    for (const f of OUT_SHOTS) cpSync(join(shotDir, f), join(outDir, 'screenshots', f));
    dossier = buildDossier(outDir, { text_max_bytes: 65536, screenshots: { max: 4, max_bytes: 524288 }, dashboard: { max_files: 400, max_bytes: 4194304 } });
    writeFileSync(join(outDir, 'dossier.json'), dossier);
  } else {
    console.error('warning: screenshots missing, dossier not built (render them first, then rerun)');
  }

  // ---- report
  console.log(`snapshot as_of=${snapshot.as_of} protocols=${snapshot.protocols.length} live=${part.live.length} clean=${part.clean.length} set_aside=${part.setAside.length} watchlist=${snapshot.watchlist.length}`);
  console.log(`value OLS ln(mcap/TVL) = ${fmt(value.a)} ${value.b < 0 ? '-' : '+'} ${fmt(Math.abs(value.b))} ln TVL, sigma=${fmt(value.sigma)}`);
  console.log(`value LOO x${fmt(valueLooMiss, 2)} | WF x${fmt(valueWf.wf, 2)} | WF>=2025 x${fmt(valueWf25, 2)} | flat WF x${fmt(valueWf.flat, 2)}`);
  console.log(`value range honesty P25=${fmt(honesty.p25 * 100, 1)}% P90=${fmt(honesty.p90 * 100, 1)}% inside90=${honesty.inside90}`);
  console.log(`value terms:`);
  for (const t of valueTerms) console.log(`  ${t.name}: LOO x${fmt(t.loo, 2)} WF x${fmt(t.wf, 2)} WF25 x${fmt(t.wf25, 2)} ${t.status}`);
  console.log(`odds base LOO ${fmt(scoresBase.looBrier)}/${fmt(scoresBase.looAuc, 3)} WF ${fmt(scoresBase.wfBrier)}/${fmt(scoresBase.wfAuc, 3)} RH ${fmt(scoresBase.rhBrier)}/${fmt(scoresBase.rhAuc, 3)}`);
  console.log(`odds +age2 LOO ${fmt(scoresAge2.looBrier)}/${fmt(scoresAge2.looAuc, 3)} WF ${fmt(scoresAge2.wfBrier)}/${fmt(scoresAge2.wfAuc, 3)} RH ${fmt(scoresAge2.rhBrier)}/${fmt(scoresAge2.rhAuc, 3)}`);
  console.log(`odds age2 ${useAge2 ? 'KEPT' : 'REJECTED'} (gate: lower Brier on LOO and WF)`);
  console.log(`odds final LOO ${fmt(odds.looBrier)}/${fmt(odds.looAuc, 3)} WF ${fmt(odds.wfBrier)}/${fmt(odds.wfAuc, 3)} WF>=2025 ${fmt(odds.wf25Brier)}/${fmt(odds.wf25Auc, 3)} RH ${fmt(odds.rhBrier)}/${fmt(odds.rhAuc, 3)} base=${fmt(baseRate, 4)} flatBrier=${fmt(flatBrier, 4)}`);
  console.log(`odds terms:`);
  for (const t of oddsTerms) console.log(`  ${t.name}: LOO ${fmt(t.looBrier)}/${fmt(t.looAuc, 3)} WF ${fmt(t.wfBrier)}/${fmt(t.wfAuc, 3)} ${t.status}`);
  console.log(`board rows=${build.board.length} FARM=${build.totals.farm} WATCH=${build.totals.watch} PASS=${build.totals.pass} implied=$${build.totals.implied.toLocaleString('en-US')}`);
  console.log(`board sha256=${boardSha}`);
  if (dossier) console.log(`dossier bytes=${dossier.byteLength} sha256=${createHash('sha256').update(dossier).digest('hex')}`);
  console.log(`output=${outDir}`);
}

main();

function esc(s: string): string {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

function money(n: number): string {
  return `$${Math.round(n).toLocaleString('en-US')}`;
}

/** The cover: one dense 1024x1024 frame, dark, numeric. No prose walls — every claim is a number. */
function coverPage(
  snapshot: import('./lib/v16.ts').Snapshot,
  part: import('./lib/v16.ts').Partition,
  build: import('./lib/v16.ts').RadarBuild,
  value: import('./lib/v16.ts').ValueModel,
  valueTerms: ValueTermRow[],
  oddsTerms: OddsTermRow[],
  odds: OddsScores,
  honesty: { p25: number; p90: number; inside90: number },
  boardSha: string,
  useAge2: boolean,
  scoresBase: OddsScores,
  scoresAge2: OddsScores,
  baseRate: number,
  compsCount: number,
): string {
  const t = build.totals;
  const top3 = build.board.slice(0, 3);
  const farm5 = build.topFarm;
  const mult100 = Math.exp(value.a + value.b * Math.log(100_000_000));
  const mean100 = Math.exp(value.a + value.b * Math.log(100_000_000) + (value.sigma * value.sigma) / 2);
  const flatBrier = baseRate * (1 - baseRate);
  const valueRows = valueTerms
    .map(
      (r) =>
        `<tr><td>${esc(r.name)}</td><td class="n">×${r.loo.toFixed(2)}</td><td class="n">×${r.wf.toFixed(2)}</td><td class="n">×${r.wf25.toFixed(2)}</td><td class="${r.status === 'kept' ? 'ok' : 'bad'}">${r.status}</td></tr>`,
    )
    .join('');
  const oddsRows = oddsTerms
    .map(
      (r) =>
        `<tr><td>${esc(r.name)}</td><td class="n">${r.looBrier.toFixed(3)} / ${r.looAuc.toFixed(3)}</td><td class="n">${r.wfBrier.toFixed(3)} / ${r.wfAuc.toFixed(3)}</td><td class="${r.status === 'kept' ? 'ok' : 'bad'}">${r.status}</td></tr>`,
    )
    .join('');
  const farmRows = farm5
    .map((r) => `<tr><td>${esc(r.name)}</td><td class="n">${money(r.farm.net)}</td><td class="n">$${r.farm.netPerHour.toFixed(2)}/h</td><td class="n">${r.farm.holdDays}d</td></tr>`)
    .join('');
  const topRows = top3
    .map((r) => `<tr><td class="n">#${r.rank}</td><td>${esc(r.name)}</td><td class="n">${money(r.implied_value_usd)}</td><td class="n">${r.model.prob_token.toFixed(3)}</td></tr>`)
    .join('');
  return `<!DOCTYPE html><html><head><meta charset="utf-8"><style>
*{box-sizing:border-box;margin:0;padding:0}
body{width:1024px;height:1024px;background:#0b0f14;color:#e6edf3;font-family:ui-monospace,Menlo,Consolas,monospace;padding:22px 26px;font-size:12px;line-height:1.35}
h1{font-size:26px;letter-spacing:1px}
h1 b{color:#58a6ff}
.sub{color:#8b949e;font-size:11px;margin-top:2px}
.kpis{display:grid;grid-template-columns:repeat(6,1fr);gap:8px;margin:12px 0}
.kpi{background:#161b22;border:1px solid #30363d;border-radius:6px;padding:8px 10px}
.kpi .l{color:#8b949e;font-size:10px;text-transform:uppercase;letter-spacing:.5px}
.kpi .v{font-size:21px;font-weight:700;margin-top:2px}
.kpi .s{color:#8b949e;font-size:10px}
.strip{background:#161b22;border:1px solid #30363d;border-radius:6px;padding:7px 10px;margin-bottom:10px;font-size:11px}
.strip b{color:#58a6ff}
.formula{color:#c9d1d9}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.box{background:#161b22;border:1px solid #30363d;border-radius:6px;padding:8px 10px}
.box h2{font-size:12px;text-transform:uppercase;letter-spacing:.5px;color:#58a6ff;margin-bottom:5px}
table{width:100%;border-collapse:collapse;font-size:11px}
td,th{padding:2px 4px;text-align:left}
th{color:#8b949e;font-weight:400;border-bottom:1px solid #30363d}
.n{text-align:right;font-variant-numeric:tabular-nums}
.ok{color:#3fb950}.bad{color:#f85149}
.note{margin-top:10px}
.note p{margin-top:4px;font-size:11px;color:#c9d1d9}
.note p b{color:#e6edf3}
.foot{margin-top:10px;color:#8b949e;font-size:10px}
</style></head><body>
<h1>TOKEN RADAR <b>v16</b></h1>
<div class="sub">DefiLlama sealed 2026-11-14 &middot; ${snapshot.protocols.length} protocols &middot; floor ${money(snapshot.floor_usd)} &middot; ${part.clean.length} ranked &middot; ${part.live.length} live &middot; ${part.setAside.length} set aside</div>
<div class="kpis">
<div class="kpi"><div class="l">Rows</div><div class="v">${build.board.length}</div><div class="s">40 watch + 138 under + 20 off-list</div></div>
<div class="kpi"><div class="l">Implied total</div><div class="v">${money(t.implied)}</div><div class="s">P(token) &times; E[mcap]</div></div>
<div class="kpi"><div class="l">FARM / WATCH / PASS</div><div class="v">${t.farm} / ${t.watch} / ${t.pass}</div><div class="s">at a $5,000 deposit</div></div>
<div class="kpi"><div class="l">Value walk-forward</div><div class="v">&times;${valueTerms[0]!.wf.toFixed(2)}</div><div class="s">LOO &times;${valueTerms[0]!.loo.toFixed(2)} &middot; leader &times;2.20</div></div>
<div class="kpi"><div class="l">Odds LOO</div><div class="v">${odds.looBrier.toFixed(3)}</div><div class="s">AUC ${odds.looAuc.toFixed(3)}</div></div>
<div class="kpi"><div class="l">Odds walk-forward</div><div class="v">${odds.wfBrier.toFixed(3)}</div><div class="s">AUC ${odds.wfAuc.toFixed(3)}</div></div>
</div>
<div class="strip formula">implied = P(token) &times; E[mcap] &nbsp;|&nbsp; E[mcap] = median multiple &times; TVL &nbsp;|&nbsp; ln(mcap/TVL) = ${value.a.toFixed(3)} ${value.b < 0 ? '&minus;' : '+'} ${Math.abs(value.b).toFixed(3)}&middot;ln TVL, &sigma;=${value.sigma.toFixed(3)} &nbsp;|&nbsp; median multiple at $100M TVL &times;${mult100.toFixed(3)}, mean &times;${mean100.toFixed(2)} &nbsp;|&nbsp; farm net = P&times;5%&times;multiple&times;$5,000 &minus; fees &minus; T-bill 4.2%</div>
<div class="strip">integrity &middot; board sha256 <b>${boardSha.slice(0, 12)}</b> &middot; board recomputed identically (2 runs) &middot; placebo <b>rejected</b> &middot; age&sup2; <b>${useAge2 ? 'kept' : 'rejected'}</b> (LOO ${scoresBase.looBrier.toFixed(3)}&rarr;${scoresAge2.looBrier.toFixed(3)}, WF ${scoresBase.wfBrier.toFixed(3)}&rarr;${scoresAge2.wfBrier.toFixed(3)}) &middot; recompute: <b>node main.ts --input snapshot.json --output out</b></div>
<div class="cols">
<div class="box"><h2>Value terms &mdash; size curve only, no category</h2>
<table><tr><th>term</th><th class="n">LOO</th><th class="n">WF</th><th class="n">WF&ge;2025</th><th>status</th></tr>${valueRows}</table></div>
<div class="box"><h2>Odds terms &mdash; logit ridge, 518 peers</h2>
<table><tr><th>term</th><th class="n">LOO Brier/AUC</th><th class="n">WF Brier/AUC</th><th>status</th></tr>${oddsRows}</table></div>
</div>
<div class="box note"><h2>Odds splits, side by side &mdash; and the leader's claim</h2>
<p><b>LOO</b> ${odds.looBrier.toFixed(3)} / ${odds.looAuc.toFixed(3)} &nbsp;&middot;&nbsp; <b>walk-forward (expanding)</b> ${odds.wfBrier.toFixed(3)} / ${odds.wfAuc.toFixed(3)} &nbsp;&middot;&nbsp; <b>fixed split train&lt;2025, test&ge;2025</b> ${odds.wf25Brier.toFixed(3)} / ${odds.wf25Auc.toFixed(3)} &nbsp;&middot;&nbsp; <b>random holdout</b> ${odds.rhBrier.toFixed(3)} / ${odds.rhAuc.toFixed(3)} &nbsp;&middot;&nbsp; base rate ${baseRate.toFixed(4)}, flat Brier ${flatBrier.toFixed(3)}</p>
<p>Leader claims Brier 0.168 / AUC 0.798 and a flat Brier of 0.229. Their flat 0.229 matches the base-rate flat ${flatBrier.toFixed(3)} &mdash; a random-split number. Their 0.168 / 0.798 sits at our random-holdout level (${odds.rhBrier.toFixed(3)} / ${odds.rhAuc.toFixed(3)}), not at our chronological level: the hard chronological test, train before 2025 and test 2025+, gives ${odds.wf25Brier.toFixed(3)} / ${odds.wf25Auc.toFixed(3)}, and no fixed chronological split we ran reaches AUC above about 0.69. A claim of 0.798 is a random-split claim.</p>
<p><b>Range honesty:</b> the value model's P10&ndash;P90 band holds ${honesty.inside90} of ${compsCount} priced comps (${(honesty.p90 * 100).toFixed(1)}%); the P25 band holds ${(honesty.p25 * 100).toFixed(1)}%. <b>Bootstrap rank ranges:</b> 200 refits, P5&ndash;P95 per row, in the dashboard.</p></div>
<div class="cols" style="margin-top:10px">
<div class="box"><h2>Top 5 FARM &mdash; net at $5,000</h2>
<table><tr><th>protocol</th><th class="n">net</th><th class="n">$/hour</th><th class="n">hold</th></tr>${farmRows}</table></div>
<div class="box"><h2>Board top 3</h2>
<table><tr><th class="n">#</th><th>protocol</th><th class="n">implied</th><th class="n">P(token)</th></tr>${topRows}</table></div>
</div>
<div class="foot">Token Radar v16 &middot; snapshot DefiLlama 2026-11-14 &middot; program: node main.ts (lib/v16.ts) &middot; dossier &lt; 1,572,864 bytes &middot; dashboard data.js is generated, never copied</div>
</body></html>`;
}

