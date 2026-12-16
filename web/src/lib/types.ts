/** Shapes returned by the Retail Guard FastAPI server (server/services.py serializers). */

export type Role = 'ADMIN' | 'SUPERVISOR' | 'CASHIER';
export type Behavior = 'CONCEALMENT' | 'DAMAGE' | 'UNSCANNED' | 'MANUAL';
export type IncidentStatus = 'OPEN' | 'ESCALATED' | 'RESOLVED';
export type Severity = 'HIGH' | 'MEDIUM' | 'LOW';
export type Resolution = 'FALSE_POSITIVE' | 'ITEM_SURRENDERED' | 'ITEM_PAID' | null;
export type ResolveAction = 'clear' | 'surrendered' | 'paid' | 'escalate';
export type AlertLang = 'en' | 'hi' | 'hinglish';

export interface User {
  id: number;
  username: string;
  display_name: string;
  role: Role;
}

export interface CameraRef {
  id: number;
  code: string;
  name: string;
  floor: string;
  section: string;
}

export interface Clip {
  id: number;
  status: string;
  url: string | null;
  duration_s: number | null;
  pre_event_s: number | null;
  post_event_s: number | null;
  width: number | null;
  height: number | null;
  fps: number | null;
  size_bytes: number | null;
  sha256: string | null;
  faces_blurred: boolean;
}

export interface CartItem {
  id: number;
  sku: string | null;
  item_name: string;
  price: number | null;
  qty: number;
  status: string; // IN_CART, RETURNED, BILLED, MISSING
  incident_id: number | null;
  added_at: string;
}

export interface Lock {
  id: number;
  terminal: string | null;
  customer_code: string | null;
  incident_id: number | null;
  is_locked: boolean;
  lock_reason: string | null;
  locked_at: string | null;
  released_at: string | null;
  release_reason: string | null;
}

export interface AuditEntry {
  at: string;
  actor: string;
  action: string;
  details: Record<string, unknown> | null;
}

export interface Incident {
  id: number;
  event_uid: string;
  behavior_type: Behavior;
  confidence: number;
  severity: Severity;
  status: IncidentStatus;
  resolution: Resolution;
  event_at: string;
  resolved_at: string | null;
  track_id: number | null;
  customer_code: string | null;
  camera: CameraRef | null;
  clip: Clip | null;
  text: string;
  model_name: string | null;
  resolution_note: string | null;
  /** Recognised visitor (face recognition on), else null. */
  visitor_code?: string | null;
  // full view only
  visitor?: Visitor;
  texts?: Record<AlertLang, string>;
  locks?: Lock[];
  audit?: AuditEntry[];
  cart?: CartItem[];
}

export interface Terminal {
  id: number;
  code: string;
  name: string;
  state: string; // IDLE, SCANNING, LOCKED
  customer_code: string | null;
  last_seen_at: string | null;
  lock: Lock | null;
}

export interface Camera extends CameraRef {
  status: 'ONLINE' | 'OFFLINE' | 'DEGRADED' | string;
  is_entry: boolean;
  last_heartbeat_at: string | null;
  fps: number | null;
  latency_ms: number | null;
  people: number | null;
  products?: number | null;
  bags?: number | null;
  buffered_frames: number | null;
}

/** One live frame's detections, in that frame's pixels (from the edge, edge/objects.py scene()). */
export interface ScenePerson {
  id: number;
  score: number;
  box: [number, number, number, number];
  /** 17 COCO keypoints as [x, y] or null; head points 0-4 are always null (heads are blurred). */
  kpts: ([number, number] | null)[];
  /** Visitor id when face recognition is on and this person was recognised. */
  visitor?: string | null;
  watch?: boolean;
}

export interface SceneObject {
  label: 'product' | 'bag' | string;
  name: string;
  box: [number, number, number, number];
  score: number;
  id?: number;
  held_by?: number;
  carried_by?: number;
}

export interface Scene {
  w: number;
  h: number;
  ts?: number;
  people: ScenePerson[];
  objects: SceneObject[];
}

export interface Detections {
  camera: string;
  frame_ts: number;
  scene: Scene | null;
}

export interface Stats {
  last_24h: Record<string, number>;
  open_now: number;
  active_locks: number;
  false_positive_rate: number | null;
  cameras_online: number;
  cameras_total: number;
}

export interface Health {
  database: { ok: boolean; dialect: string; latency_ms: number };
  redis: { ok: boolean; mode: string; latency_ms: number | null; memory_mb: number | null };
  websocket_clients: number;
  edge_nodes: { name: string; version: string | null; online: boolean; age_s: number | null; stats: Record<string, number> | null }[];
  storage: { clips: number; clips_mb: number; disk_free_gb: number; disk_total_gb: number };
  server_time: string;
}

export interface StoreConfig {
  store: { code: string; name: string; city: string | null; timezone: string };
  settings: Record<string, number | string[]>;
  defaults: Record<string, number | string[]>;
  privacy: { customer_pii_allowed: boolean; face_images_stored: boolean; face_recognition: boolean; face_key_set: boolean; lock_policy: string };
}

export interface CheckFlagResult {
  status: 'CLEAR' | 'LOCKED' | 'OVERRIDDEN' | string;
  locked: boolean;
  flag: { reason: string; incident_ids: number[]; behaviors: string[] } | null;
  latency_ms?: number;
}

export interface SearchResult {
  text: string;
  understood: string;
  count: number;
  incident_ids: number[];
}

export interface IncidentFilter {
  status?: IncidentStatus[];
  behavior?: Behavior[];
  ids?: number[];
}

/** A recognised visitor: pseudonymous code, no picture (face recognition, server/faces.py). */
export interface Visitor {
  visitor_code: string;
  visit_count: number;
  first_seen_at: string;
  last_seen_at: string;
  customer_code: string | null;
  watch: boolean;
  watch_reason: string | null;
  watch_at: string | null;
  watch_by: string | null;
  model: string;
  incidents: number;
}

export interface VisitorDetail extends Visitor {
  sightings: { at: string; camera: string | null; camera_code: string | null; track_id: number | null; similarity: number | null }[];
  incident_list: { id: number; behavior_type: Behavior; status: IncidentStatus; resolution: Resolution; event_at: string }[];
}

export interface WatchSeen {
  visitor_code: string;
  seen_at: string;
  reason: string | null;
  camera: string | null;
  camera_code: string | null;
  track_id: number | null;
}

export interface VisitorList {
  enabled: boolean;
  total: number;
  watchlist: number;
  seen_24h: number;
  retention_days: number;
  watch_seen: WatchSeen[];
  visitors: Visitor[];
}
