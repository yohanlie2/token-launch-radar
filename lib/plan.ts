// Farm-plan builder for token-radar-01.
//
// Every ranked protocol gets an 8-step plan. The steps are built from a small
// table of templates with slots for the protocol's name, its chains and the
// plan cap, so the same plan is cheap to render in the dashboard: the page
// carries the same table and rebuilds the identical strings from the row's
// category and chains. A step is one concrete action with a gas cost (in
// transactions on the protocol's first chain) and hands-on minutes, so the
// farm verdict can be costed instead of guessed.
//
// The plan skeleton is fixed: set up, fund, three category actions, keep
// using it weekly, claim, unwind. Only the middle three steps depend on the
// protocol's category.

export interface StepTemplate {
  id: string;
  /** Text with {name}, {c0}, {c1} and {amt} slots. */
  text: string;
  /** Transactions on the protocol's first chain. */
  txs: number;
  /** Hands-on minutes. */
  minutes: number;
}

/** Gas in USD for one transaction on each chain; anything unlisted is $1. */
export const GAS_USD: Record<string, number> = {
  Ethereum: 8,
  Arbitrum: 0.3,
  Base: 0.1,
  Optimism: 0.2,
  Solana: 0.01,
  BSC: 0.2,
  Polygon: 0.05,
  Avalanche: 0.5,
  zkSync: 0.3,
  Linea: 0.2,
  Scroll: 0.2,
  Blast: 0.1,
  Mantle: 0.1,
  Mode: 0.05,
};

export const PLAN_CAP_USD = 10_000;
export const DROP_SHARE = 0.075;
export const HORIZON_WEEKS = 12;
/** What an hour of the farmer's time is worth, in USD. */
export const TIME_USD_PER_HOUR = 20;

export const TEMPLATES: StepTemplate[] = [
  {
    id: 'setup',
    text: 'Open a fresh wallet just for {name} and fund it with {amt} in USDC on {c0}; keep this wallet separate from everything else so every step stays easy to prove later.',
    txs: 0,
    minutes: 15,
  },
  {
    id: 'bridge',
    text: 'Move the {amt} USDC to {c0} through the official bridge or the chain’s canonical bridge; wait for finality and confirm the receipt before touching the protocol.',
    txs: 2,
    minutes: 20,
  },
  {
    id: 'swap',
    text: 'Swap $2,000 USDC for the pool’s base asset in {name}’s {c0} market, in two trades a week apart, so the activity reads as real use instead of one burst.',
    txs: 2,
    minutes: 30,
  },
  {
    id: 'supply',
    text: 'Supply $5,000 USDC to {name} on {c0} and leave it earning for the full {weeks} weeks; withdrawing early stops the position from counting.',
    txs: 1,
    minutes: 20,
  },
  {
    id: 'borrow',
    text: 'Borrow $2,000 against the supplied USDC on {name}, swap it back to USDC and repay within a week; keep the health factor above 2.0 the whole time.',
    txs: 3,
    minutes: 45,
  },
  {
    id: 'liquidity',
    text: 'Add $3,000 to {name}’s deepest USDC pair pool on {c0} as liquidity; hold the LP position for {weeks} weeks and collect the fees weekly.',
    txs: 2,
    minutes: 30,
  },
  {
    id: 'vault',
    text: 'Deposit $5,000 USDC into {name}’s highest-TVL vault on {c0}; check the vault’s strategy page first and skip any vault under $1M TVL.',
    txs: 1,
    minutes: 20,
  },
  {
    id: 'restake',
    text: 'Restake $3,000 of staked ETH through {name} on {c0}; keep the position for {weeks} weeks and do not unstake in the middle of the period.',
    txs: 2,
    minutes: 25,
  },
  {
    id: 'perps',
    text: 'Open a $1,000 long with 2x leverage on {name}’s {c0} market, close it after a week and repeat monthly; never risk more than $1,000 on one trade.',
    txs: 4,
    minutes: 40,
  },
  {
    id: 'cdp',
    text: 'Mint $2,000 of {name}’s stablecoin against $5,000 of collateral on {c0}; keep the collateral ratio above 200% and repay before week {weeks}.',
    txs: 2,
    minutes: 30,
  },
  {
    id: 'rwa',
    text: 'Buy $2,000 of {name}’s tokenised asset on {c0} and hold it for the full {weeks} weeks; save the purchase transaction hash for any future claim form.',
    txs: 1,
    minutes: 20,
  },
  {
    id: 'predict',
    text: 'Place three $100 prediction positions on {name} over the {weeks} weeks on {c0}, spaced a month apart; small spaced bets read as genuine use.',
    txs: 3,
    minutes: 30,
  },
  {
    id: 'weekly',
    text: 'Use {name} on {c0} at least once a week for {weeks} weeks — a swap, a deposit or a claim — so the address shows {weeks} weeks of activity, not one day.',
    txs: 4,
    minutes: 60,
  },
  {
    id: 'claim',
    text: 'In week {weeks}, check {name}’s claim page and docs for a token announcement; if a claim opens, claim within 48 hours and write down the gas paid.',
    txs: 1,
    minutes: 15,
  },
  {
    id: 'unwind',
    text: 'After week {weeks}, unwind in order: close borrows, remove liquidity, then bridge back to your main funds; leave $50 behind so the address stays funded for the claim.',
    txs: 3,
    minutes: 30,
  },
];

const BY_ID: Record<string, StepTemplate> = Object.fromEntries(
  TEMPLATES.map((t) => [t.id, t]),
);

/** The three category actions for a protocol, by its DefiLlama category. */
export function categorySteps(category: string | null): [string, string, string] {
  switch (category) {
    case 'Dexs':
      return ['swap', 'liquidity', 'supply'];
    case 'Lending':
      return ['supply', 'borrow', 'liquidity'];
    case 'Yield':
      return ['vault', 'supply', 'liquidity'];
    case 'Restaking':
      return ['restake', 'vault', 'supply'];
    case 'Derivatives':
      return ['perps', 'swap', 'liquidity'];
    case 'CDP':
      return ['cdp', 'supply', 'vault'];
    case 'RWA':
      return ['rwa', 'vault', 'supply'];
    case 'Prediction Market':
      return ['predict', 'swap', 'weekly'];
    default:
      return ['vault', 'swap', 'supply'];
  }
}

/** The eight template ids of a protocol's plan, in order. */
export function planTemplateIds(category: string | null): string[] {
  const [a, b, c] = categorySteps(category);
  return ['setup', 'bridge', a, b, c, 'weekly', 'claim', 'unwind'];
}

export interface FilledStep {
  text: string;
  txs: number;
  minutes: number;
}

function fill(t: StepTemplate, name: string, chains: string[]): FilledStep {
  const c0 = chains[0] ?? 'Ethereum';
  const c1 = chains[1] ?? c0;
  const amt = `$${PLAN_CAP_USD.toLocaleString('en-US')}`;
  return {
    text: t.text
      .replaceAll('{name}', name)
      .replaceAll('{c0}', c0)
      .replaceAll('{c1}', c1)
      .replaceAll('{amt}', amt)
      .replaceAll('{weeks}', String(HORIZON_WEEKS)),
    txs: t.txs,
    minutes: t.minutes,
  };
}

/** Build the eight filled steps for one protocol. */
export function buildPlan(
  name: string,
  category: string | null,
  chains: string[],
): FilledStep[] {
  return planTemplateIds(category).map((id) => fill(BY_ID[id]!, name, chains));
}

/** Gas cost of a plan, in USD, at the protocol's first chain. */
export function planGasUsd(steps: FilledStep[], chains: string[]): number {
  const perTx = GAS_USD[chains[0] ?? 'Ethereum'] ?? 1;
  return steps.reduce((sum, s) => sum + s.txs * perTx, 0);
}

/** Hands-on time of a plan, in hours. */
export function planHours(steps: FilledStep[]): number {
  return steps.reduce((sum, s) => sum + s.minutes, 0) / 60;
}

export type Verdict = 'Farm now' | 'Marginal' | 'Skip';

/**
 * The farm verdict for one protocol. Expected value is the protocol's implied
 * value times the drop share, pro-rata by the plan cap against its TVL: a
 * $10,000 position earns its share of the farmers' pool. Net subtracts gas
 * and values the farmer's time at $20 an hour; net per hour is what is left
 * after paying yourself that wage.
 */
export function farmVerdict(
  impliedValueUsd: number,
  tvlUsd: number,
  gasUsd: number,
  hours: number,
): { expectedUsd: number; netUsd: number; netPerHour: number; verdict: Verdict } {
  const expectedUsd = impliedValueUsd * DROP_SHARE * (PLAN_CAP_USD / tvlUsd);
  const netUsd = expectedUsd - gasUsd - hours * TIME_USD_PER_HOUR;
  const netPerHour = netUsd / hours;
  const verdict: Verdict =
    netPerHour >= 25 ? 'Farm now' : netPerHour >= 0 ? 'Marginal' : 'Skip';
  return { expectedUsd, netUsd, netPerHour, verdict };
}
