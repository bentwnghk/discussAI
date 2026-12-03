// Session security settings. The server-side rules (session lifetime cap and
// concurrent-session limit) live in src/lib/auth.ts and src/lib/db/user-sessions.ts;
// the client-side idle timeout in src/components/session-idle-timeout.tsx.

/** 3 days, in seconds. */
export const DEFAULT_SESSION_MAX_AGE_SECONDS = 3 * 24 * 60 * 60;
export const DEFAULT_MAX_CONCURRENT_SESSIONS = 3;
export const DEFAULT_SESSION_IDLE_TIMEOUT_MINUTES = 30;

function positiveInteger(raw: string | undefined): number | null {
  const value = Number(raw?.trim());
  return Number.isInteger(value) && value > 0 ? value : null;
}

/**
 * Maximum session lifetime in seconds, counted from sign-in: a session ends
 * this long after it started, however actively it is used. NextAuth also uses
 * it as the idle expiry of the session cookie. Missing or invalid values fall
 * back to 3 days.
 */
export function getSessionMaxAgeSeconds(): number {
  return (
    positiveInteger(process.env.SESSION_MAX_AGE) ??
    DEFAULT_SESSION_MAX_AGE_SECONDS
  );
}

/**
 * How many sessions a user may have open at once. Signing in past this limit
 * ends the user's oldest sessions. `0` disables the limit.
 */
export function getMaxConcurrentSessions(): number {
  const raw = process.env.MAX_CONCURRENT_SESSIONS?.trim();
  if (raw === "0") return 0;
  return positiveInteger(raw) ?? DEFAULT_MAX_CONCURRENT_SESSIONS;
}

/**
 * Minutes without user activity before the browser signs the user out. `0`
 * disables it. A value at or above SESSION_MAX_AGE has no effect, since the
 * server ends the session first.
 */
export function getSessionIdleTimeoutMinutes(): number {
  const raw = process.env.SESSION_IDLE_TIMEOUT_MINUTES?.trim();
  if (raw === "0") return 0;
  return positiveInteger(raw) ?? DEFAULT_SESSION_IDLE_TIMEOUT_MINUTES;
}
