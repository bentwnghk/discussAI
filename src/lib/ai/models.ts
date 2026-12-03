const DEFAULT_FALLBACK_MODEL = "gpt-4.1-mini";

/**
 * Last-resort model used when no purpose-specific model env var is set.
 * Configurable via the FALLBACK_MODEL environment variable.
 */
export function getFallbackModel(): string {
  return process.env.FALLBACK_MODEL?.trim() || DEFAULT_FALLBACK_MODEL;
}
