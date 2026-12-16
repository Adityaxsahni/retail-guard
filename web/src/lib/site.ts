// Public site settings. NEXT_PUBLIC_* values are inlined into the browser bundle at build
// time, so only non-secret configuration may live here.

export const SITE_NAME = "Retail Guard";
export const SITE_SUBNAME = "DrishtiCart";
export const SITE_URL = (process.env.NEXT_PUBLIC_SITE_URL || "http://localhost:3000").replace(/\/$/, "");
export const SITE_DESCRIPTION =
  "Low-cost theft and unscanned-item checks for small Indian stores, using the CCTV they already have. Heads blurred, no face pictures, and a person makes every decision.";
export const CONTACT_EMAIL = process.env.NEXT_PUBLIC_CONTACT_EMAIL ?? "team@drishticart.example";
/** Default store server shown on the sign-in page (the v2 FastAPI backend). Empty = same origin. */
export const DEFAULT_API_BASE = process.env.NEXT_PUBLIC_API_BASE ?? "";
export const RESULTS_DATE = "15 December 2026";
export const LEGAL_UPDATED = "16 December 2026";
