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

/**
 * The roles a viewer of the Users tab may hand out: all of them for a
 * super-admin, the assignable subset for an admin. The role filter and each
 * row's role editor build their options from this, matching what the users
 * PATCH route (src/app/api/admin/users/[id]/route.ts) enforces server-side.
 */
export function assignableRoles(viewerRole: UserRole): readonly UserRole[] {
  return viewerRole === "super-admin" ? USER_ROLES : ADMIN_ASSIGNABLE_ROLES;
}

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
