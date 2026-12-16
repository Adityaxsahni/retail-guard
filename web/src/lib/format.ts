import type { Behavior, IncidentStatus, Resolution, ResolveAction, Severity } from './types';

export const BEHAVIOR_LABEL: Record<Behavior, string> = {
  CONCEALMENT: 'Possible concealment',
  DAMAGE: 'Possible damage',
  UNSCANNED: 'Unscanned items',
  MANUAL: 'Flagged by staff',
};

export const STATUS_LABEL: Record<IncidentStatus, string> = {
  OPEN: 'Open',
  ESCALATED: 'Escalated',
  RESOLVED: 'Resolved',
};

export const RESOLUTION_LABEL: Record<Exclude<Resolution, null>, string> = {
  FALSE_POSITIVE: 'False alarm',
  ITEM_SURRENDERED: 'Item surrendered',
  ITEM_PAID: 'Item paid',
};

export const ACTION_COPY: Record<ResolveAction, { label: string; confirm: string; done: string }> = {
  clear: { label: 'Clear, false alarm', confirm: 'Mark this as a false alarm. The checkout hold for this customer is released.', done: 'Cleared as false alarm' },
  surrendered: { label: 'Item surrendered', confirm: 'The customer handed the item back. It is marked returned and the hold is released.', done: 'Marked surrendered' },
  paid: { label: 'Customer paid', confirm: 'The customer pays for the item. The hold is released so billing can continue.', done: 'Marked paid' },
  escalate: { label: 'Escalate to manager', confirm: 'The hold stays on while the manager talks to the customer. Resolve it afterwards.', done: 'Escalated' },
};

/** Tone for chips and text: never colour alone, always paired with a word. */
export function statusTone(s: IncidentStatus): 'accent' | 'warn' | 'good' {
  return s === 'OPEN' ? 'accent' : s === 'ESCALATED' ? 'warn' : 'good';
}

export function severityTone(s: Severity): 'accent' | 'warn' | 'muted' {
  return s === 'HIGH' ? 'accent' : s === 'MEDIUM' ? 'warn' : 'muted';
}

/** Confidence as a word plus the percentage (DESIGN.md: never colour alone). */
export function confidenceWord(p: number): string {
  const pct = Math.round(p * 100);
  const word = p >= 0.85 ? 'High' : p >= 0.7 ? 'Medium' : 'Low';
  return `${word} · ${pct}%`;
}

const TZ = 'Asia/Kolkata';

/** "5:42 pm" in store time (IST). */
export function clock(iso: string | null | undefined): string {
  if (!iso) return '';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return '';
  return d.toLocaleTimeString('en-IN', { hour: 'numeric', minute: '2-digit', hour12: true, timeZone: TZ }).toLowerCase();
}

/** "16 Dec, 5:42 pm" in store time. */
export function dateTime(iso: string | null | undefined): string {
  if (!iso) return '';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return '';
  const day = d.toLocaleDateString('en-IN', { day: 'numeric', month: 'short', timeZone: TZ });
  return `${day}, ${clock(iso)}`;
}

/** "just now", "4 min ago", "2 h ago", "3 days ago". */
export function ago(iso: string | null | undefined, now: number = Date.now()): string {
  if (!iso) return 'never';
  const s = Math.max(0, Math.round((now - new Date(iso).getTime()) / 1000));
  if (s < 45) return 'just now';
  const m = Math.round(s / 60);
  if (m < 60) return `${m} min ago`;
  const h = Math.round(m / 60);
  if (h < 24) return `${h} h ago`;
  const d = Math.round(h / 24);
  return `${d} day${d === 1 ? '' : 's'} ago`;
}

export function rupees(n: number | null | undefined): string {
  if (n === null || n === undefined) return '';
  return `₹${n.toLocaleString('en-IN', { maximumFractionDigits: 2 })}`;
}

export function percent(x: number | null | undefined): string {
  if (x === null || x === undefined) return 'n/a';
  return `${Math.round(x * 1000) / 10}%`;
}

/** Normalise a typed pass code the way the server does ("c-1003 " -> "C-1003"). */
export function normaliseCode(code: string): string {
  return code.trim().toUpperCase();
}

/** Where the camera is, in a short phrase: "Floor 1 · Electronics". */
export function where(cam: { floor: string; section: string } | null | undefined): string {
  if (!cam) return 'Unknown camera';
  return `Floor ${cam.floor} · ${cam.section}`;
}

/** Cart vs bill: items the camera saw that are not billed or returned. */
export function missingFromBill<T extends { status: string }>(cart: T[]): T[] {
  return cart.filter((c) => c.status === 'IN_CART' || c.status === 'MISSING');
}
