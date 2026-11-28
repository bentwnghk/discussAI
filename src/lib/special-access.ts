// Special-access users are granted a fixed number of credits at the start of
// every month. The granting and monthly reset live in src/lib/db/credits.ts.

export function getSpecialAccessEntries(): string[] {
  return (process.env.SPECIAL_ACCESS_EMAILS || "")
    .split(",")
    .map((entry) => entry.trim().toLowerCase())
    .filter(Boolean);
}

/**
 * Whether `email` belongs to a special-access user. Each SPECIAL_ACCESS_EMAILS
 * entry is either a full email address (user@school.edu.hk) or a domain
 * (school.edu.hk or @school.edu.hk) matching every address at exactly that domain.
 */
export function isSpecialAccessEmail(email: string | null | undefined): boolean {
  if (!email) return false;
  const normalized = email.trim().toLowerCase();
  const at = normalized.lastIndexOf("@");
  if (at <= 0) return false;
  const domain = normalized.slice(at + 1);

  return getSpecialAccessEntries().some((entry) => {
    if (entry.startsWith("@")) return entry.slice(1) === domain;
    if (entry.includes("@")) return entry === normalized;
    return entry === domain;
  });
}

/** Credits granted to special-access users each month. Missing or invalid values disable the grant. */
export function getSpecialMonthlyCredits(): number {
  const value = Number(process.env.SPECIAL_MONTHLY_CREDITS || 0);
  return Number.isInteger(value) && value > 0 ? value : 0;
}
