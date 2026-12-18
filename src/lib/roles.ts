// The user roles, from most to least powerful. `student` is the default: it is
// the column default on "user" (src/lib/db/schema.ts), so a fresh Google
// sign-in lands there without any provisioning step.

export type UserRole = "super-admin" | "admin" | "teacher" | "student";

export const USER_ROLES: readonly UserRole[] = [
  "super-admin",
  "admin",
  "teacher",
  "student",
];

/** Roles that see the dashboard: everything above `student`. */
export const STAFF_ROLES: readonly UserRole[] = [
  "super-admin",
  "admin",
  "teacher",
];

/** What an admin may assign: everything except the admin levels. */
export const ADMIN_ASSIGNABLE_ROLES: readonly UserRole[] = ["teacher", "student"];

export function isUserRole(value: unknown): value is UserRole {
  return (
    typeof value === "string" && USER_ROLES.includes(value as UserRole)
  );
}

export function isStaffRole(role: string | null | undefined): boolean {
  return !!role && STAFF_ROLES.includes(role as UserRole);
}

/** The display label of a role, as the Users tab writes it. */
export function roleLabel(role: UserRole): string {
  switch (role) {
    case "super-admin":
      return "Super Admin";
    case "admin":
      return "Admin";
    case "teacher":
      return "Teacher";
    default:
      return "Student";
  }
}
