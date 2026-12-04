import { endpoints } from '../constants';

// The menu's currency symbol, from kiosk-core (products.yaml currency_symbol).
// Starts as the original rupee symbol and is replaced once the menu loads, so
// the screen shows the same symbol the kiosk speaks.
let symbol = '₹';
let loading: Promise<void> | null = null;

/** The current menu's currency symbol. */
export const currencySymbol = (): string => symbol;

/** Fetch the menu's currency symbol once. Keeps the default on any error. */
export function loadCurrencySymbol(): Promise<void> {
  if (!loading) {
    loading = (async () => {
      try {
        const res = await fetch(endpoints.menuCurrency, { signal: AbortSignal.timeout(4000) });
        if (!res.ok) return;
        const data: { currency_symbol?: unknown } = await res.json();
        if (typeof data.currency_symbol === 'string' && data.currency_symbol) {
          symbol = data.currency_symbol;
        }
      } catch {
        // Keep the default symbol.
      }
    })();
  }
  return loading;
}

/** Format a price with the menu's symbol, dropping a trailing .0 for whole values. */
export const formatMoney = (value: number | undefined): string => {
  const rounded = Math.round((value ?? 0) * 100) / 100;
  return `${symbol}${Number.isInteger(rounded) ? rounded : rounded.toFixed(2)}`;
};
