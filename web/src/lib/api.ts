import type { JourneyList, MotionFeedData } from './sim3d/types';
import type {
  AlertLang, Camera, CheckFlagResult, Detections, Visitor, VisitorDetail, VisitorList, Health, Incident, IncidentFilter, ResolveAction, SearchResult, Stats, StoreConfig, Terminal, User,
} from './types';

/**
 * Everything the staff app asks of the store server (the Retail Guard FastAPI API).
 * Kept as an interface so screens and tests can use a stand-in.
 */
export interface Backend {
  login(username: string, pin: string): Promise<{ token: string; user: User }>;
  stats(): Promise<Stats>;
  incidents(filter?: IncidentFilter, lang?: AlertLang): Promise<{ total: number; incidents: Incident[] }>;
  incident(id: number, lang?: AlertLang): Promise<Incident>;
  resolve(id: number, action: ResolveAction, note: string): Promise<{ incident: Incident; released_locks: number }>;
  terminals(): Promise<Terminal[]>;
  terminal(code: string): Promise<Terminal>;
  override(code: string, reason: string): Promise<Terminal>;
  manualLock(code: string, reason: string): Promise<Terminal>;
  checkFlag(terminalCode: string, customerCode: string): Promise<CheckFlagResult>;
  cameras(): Promise<Camera[]>;
  /** Boxes + body keypoints of the newest live frame of a camera. */
  detections(cameraCode: string): Promise<Detections>;
  /** Simulated cameras only: the shoppers' motion tracks for the 3D view (404 for a real camera). */
  motion?(cameraCode: string, opts?: { from?: number; to?: number; have?: string[] }): Promise<MotionFeedData>;
  /** Simulated store only: each shopper's path across the cameras. */
  journeys?(): Promise<JourneyList>;
  health(): Promise<Health>;
  config(): Promise<StoreConfig>;
  updateSettings(values: Record<string, number>): Promise<StoreConfig>;
  search(q: string): Promise<SearchResult>;
  /** Face recognition (supervisor and up). */
  visitors(filter?: { watch?: boolean; q?: string }): Promise<VisitorList>;
  visitor(code: string): Promise<VisitorDetail>;
  watchVisitor(code: string, watch: boolean, reason: string): Promise<Visitor>;
  eraseVisitor(code: string, reason: string): Promise<{ erased: string }>;
  eraseAllVisitors(reason: string): Promise<{ erased: number }>;
  walkthroughs(): Promise<Walkthroughs | null>;
  runWalkthrough(kind: string, customerCode?: string): Promise<{ customer_code: string; camera: string; action_at_s: number; expect_alert: boolean }>;
  /** A URL a video element or the browser can open, or null when no clip is ready. */
  clipUrl(incident: Incident): string | null;
  /** `at`: a frame_ts from detections(), so the picture is the frame the boxes belong to. */
  snapshotUrl(cameraCode: string, at?: number): string | null;
}

export interface Walkthroughs {
  available: boolean;
  kinds: Record<string, string>;
}

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

function detailMessage(status: number, data: unknown): string {
  if (data && typeof data === 'object' && 'detail' in data) {
    const d = (data as { detail: unknown }).detail;
    if (typeof d === 'string') return d;
    if (d && typeof d === 'object' && 'message' in d) return String((d as { message: unknown }).message);
    if (Array.isArray(d)) return 'Some fields are not valid';
  }
  if (status === 401) return 'Signed out. Please sign in again.';
  if (status === 403) return 'Your role cannot do this.';
  if (status === 423) return 'This till is on hold.';
  if (status === 429) return 'Too many attempts. Wait a few minutes and try again.';
  if (status >= 500) return 'The store server had a problem. Try again in a moment.';
  return `The server answered ${status}`;
}

export class HttpBackend implements Backend {
  constructor(public base: string, public token: string = '', private onUnauthorized?: () => void) {
    this.base = base.replace(/\/+$/, '');
  }

  private async req<T>(path: string, init: { method?: string; body?: unknown } = {}): Promise<T> {
    let res: Response;
    try {
      res = await fetch(`${this.base}${path}`, {
        method: init.method ?? 'GET',
        headers: {
          ...(init.body !== undefined ? { 'Content-Type': 'application/json' } : {}),
          ...(this.token ? { Authorization: `Bearer ${this.token}` } : {}),
        },
        body: init.body !== undefined ? JSON.stringify(init.body) : undefined,
      });
    } catch {
      throw new ApiError(0, `Cannot reach the store server${this.base ? ` at ${this.base}` : ''}. Check your connection.`);
    }
    const text = await res.text();
    let data: unknown = null;
    try {
      data = text ? JSON.parse(text) : null;
    } catch {
      data = text;
    }
    if (res.status === 401 && !path.startsWith('/api/auth/login')) this.onUnauthorized?.();
    if (!res.ok) throw new ApiError(res.status, detailMessage(res.status, data));
    return data as T;
  }

  login(username: string, pin: string) {
    return this.req<{ token: string; user: User }>('/api/auth/login', { method: 'POST', body: { username, pin } });
  }
  stats() {
    return this.req<Stats>('/api/stats');
  }
  incidents(filter: IncidentFilter = {}, lang: AlertLang = 'en') {
    const p = new URLSearchParams({ lang, limit: '100' });
    if (filter.status?.length) p.set('status', filter.status.join(','));
    if (filter.behavior?.length) p.set('behavior', filter.behavior.join(','));
    if (filter.ids) p.set('ids', filter.ids.join(','));
    return this.req<{ total: number; incidents: Incident[] }>(`/api/incidents?${p}`);
  }
  incident(id: number, lang: AlertLang = 'en') {
    return this.req<Incident>(`/api/incidents/${id}?lang=${lang}`);
  }
  resolve(id: number, action: ResolveAction, note: string) {
    return this.req<{ incident: Incident; released_locks: number }>(`/api/incidents/${id}/resolve`, { method: 'POST', body: { action, note } });
  }
  terminals() {
    return this.req<Terminal[]>('/api/pos/terminals');
  }
  terminal(code: string) {
    return this.req<Terminal>(`/api/pos/terminals/${encodeURIComponent(code)}`);
  }
  override(code: string, reason: string) {
    return this.req<Terminal>(`/api/pos/terminals/${encodeURIComponent(code)}/override`, { method: 'POST', body: { reason } });
  }
  manualLock(code: string, reason: string) {
    return this.req<Terminal>(`/api/pos/terminals/${encodeURIComponent(code)}/lock`, { method: 'POST', body: { reason } });
  }
  async checkFlag(terminalCode: string, customerCode: string) {
    try {
      return await this.req<CheckFlagResult>('/api/pos/check-flag', { method: 'POST', body: { terminal_code: terminalCode, customer_code: customerCode } });
    } catch (e) {
      if (e instanceof ApiError && e.status === 423) return { status: 'LOCKED', locked: true, flag: null };
      throw e;
    }
  }
  cameras() {
    return this.req<Camera[]>('/api/cameras');
  }
  health() {
    return this.req<Health>('/api/system/health');
  }
  config() {
    return this.req<StoreConfig>('/api/config');
  }
  async updateSettings(values: Record<string, number>) {
    await this.req('/api/config/settings', { method: 'PUT', body: { values } });
    return this.config();
  }
  search(q: string) {
    return this.req<SearchResult>(`/api/search?q=${encodeURIComponent(q)}`);
  }
  async walkthroughs() {
    try {
      return await this.req<Walkthroughs>('/api/system/walkthrough');
    } catch (e) {
      if (e instanceof ApiError && (e.status === 404 || e.status === 405 || e.status === 403)) return null;
      throw e;
    }
  }
  runWalkthrough(kind: string, customerCode?: string) {
    return this.req<{ customer_code: string; camera: string; action_at_s: number; expect_alert: boolean }>('/api/system/walkthrough', {
      method: 'POST',
      body: { kind, customer_code: customerCode || null },
    });
  }
  clipUrl(incident: Incident) {
    const url = incident.clip?.url;
    return url ? `${this.base}${url}?token=${encodeURIComponent(this.token)}` : null;
  }
  visitors(filter: { watch?: boolean; q?: string } = {}) {
    const p = new URLSearchParams();
    if (filter.watch !== undefined) p.set('watch', String(filter.watch));
    if (filter.q) p.set('q', filter.q);
    const qs = p.toString();
    return this.req<VisitorList>(`/api/faces${qs ? `?${qs}` : ''}`);
  }
  visitor(code: string) {
    return this.req<VisitorDetail>(`/api/faces/${encodeURIComponent(code)}`);
  }
  watchVisitor(code: string, watch: boolean, reason: string) {
    return this.req<Visitor>(`/api/faces/${encodeURIComponent(code)}/watch`, { method: 'POST', body: { watch, reason } });
  }
  eraseVisitor(code: string, reason: string) {
    return this.req<{ erased: string }>(`/api/faces/${encodeURIComponent(code)}/erase`, { method: 'POST', body: { reason } });
  }
  eraseAllVisitors(reason: string) {
    return this.req<{ erased: number }>('/api/faces/erase-all', { method: 'POST', body: { reason } });
  }
  detections(cameraCode: string) {
    return this.req<Detections>(`/api/cameras/${encodeURIComponent(cameraCode)}/detections`);
  }
  motion(cameraCode: string, opts: { from?: number; to?: number; have?: string[] } = {}) {
    const p = new URLSearchParams();
    if (opts.from !== undefined) p.set('from', opts.from.toFixed(2));
    if (opts.to !== undefined) p.set('to', opts.to.toFixed(2));
    if (opts.have?.length) p.set('have', opts.have.join(','));
    return this.req<MotionFeedData>(`/api/cameras/${encodeURIComponent(cameraCode)}/motion?${p}`);
  }
  journeys() {
    return this.req<JourneyList>('/api/sim/journeys');
  }
  snapshotUrl(cameraCode: string, at?: number) {
    const q = at !== undefined ? `&at=${at}` : `&t=${Date.now()}`;
    return `${this.base}/api/cameras/${encodeURIComponent(cameraCode)}/snapshot.jpg?token=${encodeURIComponent(this.token)}${q}`;
  }
}
