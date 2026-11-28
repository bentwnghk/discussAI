export const AUDIO_TTL_DAYS = Number(process.env.AUDIO_TTL_DAYS) || 365;
export const AUDIO_TTL_MS = AUDIO_TTL_DAYS * 24 * 60 * 60 * 1000;

const DAY_MS = 24 * 60 * 60 * 1000;

/**
 * Days from now until an ISO timestamp; negative once it is in the past.
 * Time-dependent, so call it outside component render.
 */
export function daysUntil(iso: string): number {
  return (new Date(iso).getTime() - Date.now()) / DAY_MS;
}
