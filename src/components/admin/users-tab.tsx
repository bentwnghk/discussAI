"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import { Ban, Search, ShieldCheck, ShieldOff, Table2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Badge } from "@/components/ui/badge";
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Pagination } from "@/components/admin-pagination";
import type { StaffContext } from "@/lib/db/staff";
import type { ManagedUser } from "@/lib/db/staff";
import type { ClassInfo } from "@/lib/db/classes";
import type { UserRole } from "@/lib/roles";
import { assignableRoles, roleLabel } from "@/lib/roles";

interface UsersTabProps {
  viewer: StaffContext;
  /** A filter another tab asked for (a click-through). Re-applied when it changes. */
  focus?: { schoolId?: string };
  /** Jumps to the Usage tab, filtered to this user's sessions. */
  onViewUserData: (user: Pick<ManagedUser, "id" | "role" | "email">) => void;
}

export function UsersTab({ viewer, focus, onViewUserData }: UsersTabProps) {
  const isSuperAdmin = viewer.role === "super-admin";
  // The roles this viewer may hand out: everything for a super-admin, only
  // teacher and student for an admin — what the PATCH route enforces anyway.
  const assignable = assignableRoles(viewer.role);
  const roleItems = Object.fromEntries(
    assignable.map((role) => [role, roleLabel(role)] as const)
  );
  const [users, setUsers] = useState<ManagedUser[]>([]);
  const [loading, setLoading] = useState(true);
  const [search, setSearch] = useState("");
  const [roleFilter, setRoleFilter] = useState<string>("all");
  const [classFilter, setClassFilter] = useState<string>("all");
  // Seeds a click-through's school: the tab unmounts while another tab is
  // active, so it always mounts fresh with the focus in hand — the
  // prop-change branch below only covers updates while mounted.
  const [schoolFilter, setSchoolFilter] = useState<string>(
    focus?.schoolId ?? (isSuperAdmin ? "all" : "none")
  );
  const [classes, setClasses] = useState<ClassInfo[]>([]);
  const [schools, setSchools] = useState<{ id: string; name: string }[]>([]);
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(20);

  const [editClassesFor, setEditClassesFor] = useState<ManagedUser | null>(null);

  // Another tab's click-through arriving while mounted is applied while
  // rendering, the React-endorsed way to adjust state when a prop changes.
  // One that arrives before the mount is seeded into the initial state above.
  const [lastFocus, setLastFocus] = useState<{ schoolId?: string } | undefined>(focus);
  if (focus !== lastFocus) {
    setLastFocus(focus);
    if (focus?.schoolId) {
      setSchoolFilter(focus.schoolId);
      setPage(1);
    }
  }

  const load = useCallback(async () => {
    try {
      const params = new URLSearchParams();
      if (search) params.set("q", search);
      if (roleFilter !== "all") params.set("role", roleFilter);
      if (classFilter !== "all") params.set("classId", classFilter);
      if (isSuperAdmin) {
        if (schoolFilter !== "all") params.set("schoolId", schoolFilter);
      }
      const res = await fetch(`/api/admin/users?${params}`);
      if (res.ok) {
        const data = await res.json();
        setUsers(data.users || []);
      }
    } catch {
    } finally {
      setLoading(false);
    }
  }, [search, roleFilter, classFilter, schoolFilter, isSuperAdmin]);

  const initialLoad = useRef(true);
  useEffect(() => {
    if (initialLoad.current) {
      initialLoad.current = false;
      load();
    } else {
      load();
    }
  }, [load]);

  // The class picker (within the selected school) and the school picker.
  useEffect(() => {
    (async () => {
      const params = new URLSearchParams();
      if (isSuperAdmin && schoolFilter !== "all" && schoolFilter !== "none") {
        params.set("schoolId", schoolFilter);
      }
      const res = await fetch(`/api/admin/classes?${params}`).catch(() => null);
      if (res?.ok) {
        const data = await res.json();
        setClasses(data.classes || []);
      }
      if (isSuperAdmin) {
        const schoolsRes = await fetch("/api/admin/schools").catch(() => null);
        if (schoolsRes?.ok) {
          const data = await schoolsRes.json();
          setSchools((data.schools || []).map((s: { id: string; name: string }) => ({ id: s.id, name: s.name })));
        }
      }
    })();
  }, [isSuperAdmin, schoolFilter]);

  async function patchUser(id: string, patch: Record<string, unknown>, successMessage: string) {
    const res = await fetch(`/api/admin/users/${id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      toast.error(data.error || "Failed to update the user.");
      return false;
    }
    toast.success(successMessage);
    await load();
    return true;
  }

  async function changeRole(user: ManagedUser, role: string) {
    await patchUser(user.id, { role }, `${user.name || "User"} is now ${roleLabel(role as UserRole)}.`);
  }

  async function changeSchool(user: ManagedUser, schoolId: string) {
    await patchUser(
      user.id,
      { schoolId: schoolId === "none" ? null : schoolId },
      schoolId === "none" ? `${user.name || "User"} left the school.` : "School updated."
    );
  }

  async function toggleBan(user: ManagedUser) {
    const banning = !user.banned;
    if (
      banning &&
      !confirm(
        `Ban ${user.name || user.email}? They are signed out at once and cannot sign in again until unbanned.`
      )
    )
      return;
    await patchUser(
      user.id,
      { banned: banning },
      banning ? "User banned." : "User unbanned."
    );
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-2">
        <div className="relative max-w-sm flex-1 min-w-[220px]">
          <Search className="absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-muted-foreground" />
          <Input
            type="text"
            placeholder="Search by name or email..."
            value={search}
            onChange={(e) => {
              setSearch(e.target.value);
              setPage(1);
            }}
            className="pl-9"
          />
        </div>
        <Select
          value={roleFilter}
          items={{ all: "All Roles", ...roleItems }}
          onValueChange={(v) => {
            setRoleFilter(v ?? "all");
            setPage(1);
          }}
        >
          <SelectTrigger size="sm" className="w-[150px]">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value="all">All Roles</SelectItem>
            {assignable.map((role) => (
              <SelectItem key={role} value={role}>
                {roleLabel(role)}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
        <Select
          value={classFilter}
          items={{ all: "All Classes", ...Object.fromEntries(classes.map((c) => [c.id, c.name] as const)) }}
          onValueChange={(v) => {
            setClassFilter(v ?? "all");
            setPage(1);
          }}
        >
          <SelectTrigger size="sm" className="w-[170px] max-w-full">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value="all">All Classes</SelectItem>
            {classes.map((c) => (
              <SelectItem key={c.id} value={c.id}>
                {c.name}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
        {isSuperAdmin && (
          <Select
            value={schoolFilter}
            items={{
              all: "All Schools",
              none: "No School",
              ...Object.fromEntries(schools.map((s) => [s.id, s.name] as const)),
            }}
            onValueChange={(v) => {
              setSchoolFilter(v ?? "all");
              setClassFilter("all");
              setPage(1);
            }}
          >
            <SelectTrigger size="sm" className="w-[170px] max-w-full">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="all">All Schools</SelectItem>
              <SelectItem value="none">No School</SelectItem>
              {schools.map((s) => (
                <SelectItem key={s.id} value={s.id}>
                  {s.name}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        )}
      </div>

      {loading ? (
        <Card>
          <CardContent className="py-8 text-center">
            <p className="text-muted-foreground">Loading users...</p>
          </CardContent>
        </Card>
      ) : users.length === 0 ? (
        <Card>
          <CardContent className="py-8 text-center">
            <p className="text-muted-foreground">
              {search ? `No users match "${search}"` : "No users found."}
            </p>
          </CardContent>
        </Card>
      ) : (
        <>
          <div className="rounded-md border overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b bg-muted/50">
                  <th className="p-3 text-left font-medium">User</th>
                  <th className="p-3 text-left font-medium">Role</th>
                  <th className="p-3 text-left font-medium">School</th>
                  <th className="p-3 text-left font-medium">Classes</th>
                  <th className="p-3 text-left font-medium">Last active</th>
                  <th className="p-3 text-left font-medium">Actions</th>
                </tr>
              </thead>
              <tbody>
                {users
                  .slice(
                    (Math.min(page, Math.max(1, Math.ceil(users.length / pageSize))) - 1) * pageSize,
                    Math.min(page, Math.max(1, Math.ceil(users.length / pageSize))) * pageSize
                  )
                  .map((user) => {
                    const manageable = isSuperAdmin || (user.role !== "admin" && user.role !== "super-admin");
                    return (
                      <tr
                        key={user.id}
                        className="border-b last:border-0 hover:bg-muted/30 transition-colors"
                      >
                        <td className="p-3">
                          <div className="font-medium flex items-center gap-1.5">
                            {user.name || "No name"}
                            {user.banned && (
                              <Badge variant="destructive" className="gap-1">
                                <Ban className="h-3 w-3" />
                                Banned
                              </Badge>
                            )}
                          </div>
                          <div className="text-xs text-muted-foreground">{user.email}</div>
                        </td>
                        <td className="p-3">
                          {manageable ? (
                            <Select
                              value={user.role}
                              items={roleItems}
                              onValueChange={(v) => changeRole(user, v ?? user.role)}
                            >
                              <SelectTrigger size="sm" className="w-[140px]">
                                <SelectValue />
                              </SelectTrigger>
                              <SelectContent>
                                {assignable.map((role) => (
                                  <SelectItem key={role} value={role}>
                                    {roleLabel(role)}
                                  </SelectItem>
                                ))}
                              </SelectContent>
                            </Select>
                          ) : (
                            <Badge variant="secondary" className="gap-1">
                              <ShieldCheck className="h-3 w-3" />
                              {roleLabel(user.role)}
                            </Badge>
                          )}
                        </td>
                        <td className="p-3">
                          {isSuperAdmin ? (
                            manageable ? (
                              <Select
                                value={user.schoolId ?? "none"}
                                // Base UI renders the raw value in the trigger
                                // unless the root maps values to labels.
                                items={{
                                  none: "No School",
                                  ...Object.fromEntries(schools.map((s) => [s.id, s.name] as const)),
                                }}
                                onValueChange={(v) => changeSchool(user, v ?? (user.schoolId ?? "none"))}
                              >
                                <SelectTrigger size="sm" className="w-[170px] max-w-full">
                                  <SelectValue />
                                </SelectTrigger>
                                <SelectContent>
                                  <SelectItem value="none">No School</SelectItem>
                                  {schools.map((s) => (
                                    <SelectItem key={s.id} value={s.id}>
                                      {s.name}
                                    </SelectItem>
                                  ))}
                                </SelectContent>
                              </Select>
                            ) : (
                              user.schoolName || "No School"
                            )
                          ) : user.schoolId === viewer.schoolId ? (
                            user.schoolName || "This school"
                          ) : (
                            <Button
                              variant="outline"
                              size="sm"
                              onClick={() =>
                                patchUser(user.id, { schoolId: viewer.schoolId }, "Added to your school.")
                              }
                            >
                              Add to my school
                            </Button>
                          )}
                        </td>
                        <td className="p-3 max-w-[220px]">
                          <div className="flex flex-wrap gap-1">
                            {user.classes.map((c) => (
                              <Badge key={c.id} variant="secondary">
                                {c.name}
                              </Badge>
                            ))}
                            {user.role === "student" && manageable && (
                              <Button
                                variant="outline"
                                size="sm"
                                className="h-6 px-2 text-xs"
                                onClick={() => setEditClassesFor(user)}
                              >
                                <Table2 className="mr-1 h-3 w-3" />
                                Edit
                              </Button>
                            )}
                            {user.taughtClasses.map((c) => (
                              <Badge key={c.id} variant="outline">
                                teaches {c.name}
                              </Badge>
                            ))}
                          </div>
                        </td>
                        <td className="p-3 whitespace-nowrap text-xs text-muted-foreground">
                          {user.lastSeenAt
                            ? new Date(user.lastSeenAt).toLocaleDateString("en-HK", {
                                timeZone: "Asia/Hong_Kong",
                              })
                            : "—"}
                        </td>
                        <td className="p-3">
                          <div className="flex flex-wrap gap-1">
                            {(user.role === "student" || user.role === "teacher") && (
                              <Button
                                variant="outline"
                                size="sm"
                                onClick={() => onViewUserData(user)}
                              >
                                View data
                              </Button>
                            )}
                            {manageable && user.id !== viewer.userId && (
                              <Button variant="outline" size="sm" onClick={() => toggleBan(user)}>
                                {user.banned ? (
                                  <>
                                    <ShieldOff className="mr-1 h-3 w-3" />
                                    Unban
                                  </>
                                ) : (
                                  <>
                                    <Ban className="mr-1 h-3 w-3" />
                                    Ban
                                  </>
                                )}
                              </Button>
                            )}
                          </div>
                        </td>
                      </tr>
                    );
                  })}
              </tbody>
            </table>
          </div>
          <Pagination
            total={users.length}
            pageSize={pageSize}
            currentPage={page}
            onPageChange={setPage}
            onPageSizeChange={(size) => {
              setPageSize(size);
              setPage(1);
            }}
          />
        </>
      )}

      <EditClassesDialog
        user={editClassesFor}
        classes={classes}
        onClose={() => setEditClassesFor(null)}
        onChanged={load}
      />
    </div>
  );
}

/** The student's classes as checkboxes: every set is a full sync. */
function EditClassesDialog({
  user,
  classes,
  onClose,
  onChanged,
}: {
  user: ManagedUser | null;
  classes: ClassInfo[];
  onClose: () => void;
  onChanged: () => void;
}) {
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [saving, setSaving] = useState(false);

  // A new student resets the ticked set, applied while rendering.
  const [lastUser, setLastUser] = useState<ManagedUser | null>(user);
  if (user !== lastUser) {
    setLastUser(user);
    setSelected(new Set(user?.classes.map((c) => c.id) ?? []));
  }

  async function save() {
    if (!user) return;
    setSaving(true);
    try {
      const res = await fetch(`/api/admin/users/${user.id}/classes`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ classIds: [...selected] }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        toast.error(data.error || "Failed to set the classes.");
        return;
      }
      toast.success("Classes updated.");
      onClose();
      onChanged();
    } finally {
      setSaving(false);
    }
  }

  const schoolClasses = user
    ? classes.filter((c) => c.schoolId === user.schoolId)
    : [];

  return (
    <Dialog
      open={!!user}
      onOpenChange={(open) => {
        if (!open) onClose();
      }}
    >
      <DialogContent className="sm:max-w-md max-h-[85vh] overflow-y-auto">
        <DialogHeader>
          <DialogTitle>Edit classes for {user?.name || "student"}</DialogTitle>
        </DialogHeader>
        <p className="text-xs text-muted-foreground -mt-1">
          A student may belong to several classes. Uncheck all to remove them from every class.
        </p>
        {user && !user.schoolId && (
          <p className="text-xs text-muted-foreground rounded-md border border-amber-300/60 bg-amber-100 p-2 dark:border-amber-400/30 dark:bg-amber-400/15">
            This user is not in a school yet. Assign a school first, then pick classes.
          </p>
        )}
        <div className="space-y-2">
          {schoolClasses.length === 0 ? (
            <p className="text-sm text-muted-foreground py-2">
              No classes available for this student&apos;s school yet.
            </p>
          ) : (
            schoolClasses.map((c) => (
              <label key={c.id} className="flex items-center gap-2 text-sm">
                <input
                  type="checkbox"
                  className="size-4 accent-primary"
                  checked={selected.has(c.id)}
                  onChange={(e) => {
                    const checked = e.target.checked;
                    setSelected((prev) => {
                      const next = new Set(prev);
                      if (checked) next.add(c.id);
                      else next.delete(c.id);
                      return next;
                    });
                  }}
                />
                {c.name}
                {c.form ? <span className="text-xs text-muted-foreground">{c.form}</span> : null}
              </label>
            ))
          )}
        </div>
        <div className="flex justify-end gap-2">
          <Button variant="outline" onClick={onClose}>
            Cancel
          </Button>
          <Button onClick={save} disabled={saving || !user?.schoolId} className="font-heading">
            Save
          </Button>
        </div>
      </DialogContent>
    </Dialog>
  );
}
