import { describe, expect, it } from 'vitest';

import { ApiError, HttpBackend } from './api';
import { ago, confidenceWord, missingFromBill, normaliseCode, percent, rupees, where } from './format';

describe('format', () => {
  it('describes confidence with a word and a number', () => {
    expect(confidenceWord(0.91)).toBe('High · 91%');
    expect(confidenceWord(0.72)).toBe('Medium · 72%');
    expect(confidenceWord(0.4)).toBe('Low · 40%');
  });

  it('says how long ago', () => {
    const now = Date.parse('2026-12-16T12:00:00Z');
    expect(ago('2026-12-16T11:59:50Z', now)).toBe('just now');
    expect(ago('2026-12-16T11:56:00Z', now)).toBe('4 min ago');
    expect(ago('2026-12-16T09:00:00Z', now)).toBe('3 h ago');
    expect(ago('2026-12-15T12:00:00Z', now)).toBe('1 day ago');
    expect(ago(null, now)).toBe('never');
  });

  it('formats money, percentages, codes and places', () => {
    expect(rupees(1499)).toBe('₹1,499');
    expect(percent(0.037)).toBe('3.7%');
    expect(percent(null)).toBe('n/a');
    expect(normaliseCode(' c-1003 ')).toBe('C-1003');
    expect(where({ floor: '1', section: 'Electronics' })).toBe('Floor 1 · Electronics');
  });

  it('finds cart items missing from the bill', () => {
    const cart = [{ status: 'IN_CART' }, { status: 'BILLED' }, { status: 'RETURNED' }, { status: 'MISSING' }];
    expect(missingFromBill(cart)).toHaveLength(2);
  });
});

type Call = { url: string; init: RequestInit };

function fakeFetch(responses: Array<{ status: number; body: unknown }>) {
  const calls: Call[] = [];
  const fn = async (url: string, init: RequestInit) => {
    calls.push({ url, init });
    const r = responses.shift() ?? { status: 200, body: {} };
    return new Response(JSON.stringify(r.body), { status: r.status, headers: { 'Content-Type': 'application/json' } });
  };
  globalThis.fetch = fn as unknown as typeof fetch;
  return calls;
}

describe('HttpBackend talks to the store server', () => {
  it('signs in and sends the bearer token afterwards', async () => {
    const calls = fakeFetch([
      { status: 200, body: { token: 'tok', user: { id: 1, username: 'supervisor', display_name: 'S', role: 'SUPERVISOR' } } },
      { status: 200, body: { total: 0, incidents: [] } },
    ]);
    const api = new HttpBackend('');
    const { token } = await api.login('supervisor', '2222');
    api.token = token;
    await api.incidents({ status: ['OPEN', 'ESCALATED'] }, 'hi');
    expect(calls[0].url).toBe('/api/auth/login');
    expect(JSON.parse(String(calls[0].init.body))).toEqual({ username: 'supervisor', pin: '2222' });
    expect(calls[1].url).toContain('/api/incidents?');
    expect(calls[1].url).toContain('status=OPEN%2CESCALATED');
    expect(calls[1].url).toContain('lang=hi');
    expect((calls[1].init.headers as Record<string, string>).Authorization).toBe('Bearer tok');
  });

  it('signs out on 401 and explains server errors in plain words', async () => {
    let signedOut = false;
    fakeFetch([
      { status: 401, body: { detail: 'login needed' } },
      { status: 409, body: { detail: 'incident 4 is already resolved (FALSE_POSITIVE)' } },
      { status: 429, body: {} },
    ]);
    const api = new HttpBackend('https://store.example.com/', 'old', () => (signedOut = true));
    await expect(api.stats()).rejects.toBeInstanceOf(ApiError);
    expect(signedOut).toBe(true);
    await expect(api.resolve(4, 'clear', '')).rejects.toThrow('already resolved');
    await expect(api.login('x', 'y')).rejects.toThrow('Too many attempts');
  });

  it('treats a held till as a result, not an error', async () => {
    fakeFetch([{ status: 423, body: { detail: { message: 'terminal is locked for another customer' } } }]);
    const r = await new HttpBackend('', 't').checkFlag('POS-1', 'C-1003');
    expect(r.locked).toBe(true);
  });

  it('builds clip and snapshot URLs that carry the token', () => {
    const api = new HttpBackend('https://store.example.com', 'a b');
    expect(api.clipUrl({ clip: { url: '/api/incidents/3/clip' } } as never)).toBe('https://store.example.com/api/incidents/3/clip?token=a%20b');
    expect(api.clipUrl({ clip: null } as never)).toBeNull();
    expect(api.snapshotUrl('CAM-1')).toContain('/api/cameras/CAM-1/snapshot.jpg?token=a%20b');
    expect(api.snapshotUrl('CAM-1', 1765.25)).toMatch(/snapshot\.jpg\?token=a%20b&at=1765\.25$/);
  });

  it('asks for detections, visitors, watchlist and erasure on the right routes', async () => {
    const calls = fakeFetch([]);
    const api = new HttpBackend('', 't');
    await api.detections('CAM 1');
    await api.visitors({ watch: true, q: 'V-1' });
    await api.watchVisitor('V-00001', true, 'incident #4 confirmed');
    await api.eraseVisitor('V-00001', 'customer asked');
    expect(calls.map((c) => c.url)).toEqual([
      '/api/cameras/CAM%201/detections',
      '/api/faces?watch=true&q=V-1',
      '/api/faces/V-00001/watch',
      '/api/faces/V-00001/erase',
    ]);
    expect(JSON.parse(String(calls[2].init.body))).toEqual({ watch: true, reason: 'incident #4 confirmed' });
  });
});
