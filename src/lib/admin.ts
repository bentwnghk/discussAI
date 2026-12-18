// Emails listed in ADMIN_EMAIL are super-admins: the role is written to the
// user's row at sign-in (src/lib/db/staff.ts) and, as a safety net, resolved
// from this list at read time too, so there is always a way into the app.

export function getAdminEmails(): string[] {
  const raw = process.env.ADMIN_EMAIL || "";
  return raw
    .split(",")
    .map((e) => e.trim().toLowerCase())
    .filter(Boolean);
}

export function isAdminEmail(email: string | null | undefined): boolean {
  if (!email) return false;
  return getAdminEmails().includes(email.toLowerCase());
}
