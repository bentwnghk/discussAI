"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import { Link2, Plus, RefreshCw, Search, Trash2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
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
import type { ClassInfo, ClassMemberInfo } from "@/lib/db/classes";
import { classLabel } from "@/components/admin/labels";

interface ClassesTabProps {
  viewer: StaffContext;
  /** Opens the class's sessions in the Usage tab. */
  onViewStudents: (classId: string) => void;
}

interface ManagedStudent {
  id: string;
  name: string | null;
  email: string | null;
}

export function ClassesTab({ viewer, onViewStudents }: ClassesTabProps) {
  const canDelete = viewer.role !== "teacher";
  const [classes, setClasses] = useState<ClassInfo[]>([]);
  const [loading, setLoading] = useState(true);
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(20);

  const [editOpen, setEditOpen] = useState(false);
  const [editing, setEditing] = useState<ClassInfo | null>(null);
  const [name, setName] = useState("");
  const [form, setForm] = useState("");
  const [teacherId, setTeacherId] = useState<string>("none");
  const [schoolId, setSchoolId] = useState<string>("none");
  const [saving, setSaving] = useState(false);

  const [membersClass, setMembersClass] = useState<ClassInfo | null>(null);

  const load = useCallback(async () => {
    try {
      const res = await fetch("/api/admin/classes");
      if (res.ok) {
        const data = await res.json();
        setClasses(data.classes || []);
      }
    } catch {
    } finally {
      setLoading(false);
    }
  }, []);

  const initialLoad = useRef(true);
  useEffect(() => {
    if (initialLoad.current) {
      initialLoad.current = false;
      load();
    } else {
      load();
    }
  }, [load]);

  function openCreate() {
    setEditing(null);
    setName("");
    setForm("");
    setTeacherId("none");
    setSchoolId(viewer.role === "super-admin" ? "none" : (viewer.schoolId ?? "none"));
    setEditOpen(true);
  }

  function openEdit(klass: ClassInfo) {
    setEditing(klass);
    setName(klass.name);
    setForm(klass.form ?? "");
    setTeacherId(klass.teacherId ?? "none");
    setSchoolId(klass.schoolId);
    setEditOpen(true);
  }

  async function save() {
    if (!name.trim()) {
      toast.error("Class name is required.");
      return;
    }
    setSaving(true);
    try {
      const payload: Record<string, unknown> = { name: name.trim(), form: form.trim() || null };
      if (teacherId !== "none") payload.teacherId = teacherId;
      if (viewer.role === "super-admin" && schoolId !== "none") payload.schoolId = schoolId;
      const res = await fetch(
        editing ? `/api/admin/classes/${editing.id}` : "/api/admin/classes",
        {
          method: editing ? "PATCH" : "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        }
      );
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        toast.error(data.error || "Failed to save the class.");
        return;
      }
      toast.success(editing ? "Class updated." : "Class created.");
      setEditOpen(false);
      await load();
    } finally {
      setSaving(false);
    }
  }

  async function remove(klass: ClassInfo) {
    if (
      !confirm(
        `Delete ${klass.name}? This removes all ${klass.studentCount} student assignment(s).`
      )
    )
      return;
    const res = await fetch(`/api/admin/classes/${klass.id}`, { method: "DELETE" });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      toast.error(data.error || "Failed to delete the class.");
      return;
    }
    toast.success("Class deleted.");
    await load();
  }

  const teachers = useTeachers();
  const schools = useSchools(viewer.role === "super-admin");
  const dialogTeachers = teachers.filter((t) => schoolId === "none" || t.schoolId === schoolId);

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between gap-2">
        <p className="text-sm text-muted-foreground">
          {viewer.role === "teacher"
            ? "Your classes. Students may be in more than one class."
            : "Classes of your school. Students may be in more than one class."}
        </p>
        <Button size="sm" onClick={openCreate} className="font-heading">
          <Plus className="mr-1 h-4 w-4" />
          New class
        </Button>
      </div>

      {loading ? (
        <Card>
          <CardContent className="py-8 text-center">
            <p className="text-muted-foreground">Loading classes...</p>
          </CardContent>
        </Card>
      ) : classes.length === 0 ? (
        <Card>
          <CardContent className="py-8 text-center">
            <p className="text-muted-foreground">No classes yet. Create the first one.</p>
          </CardContent>
        </Card>
      ) : (
        <>
          <div className="rounded-md border overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b bg-muted/50">
                  <th className="p-3 text-left font-medium">Class</th>
                  <th className="p-3 text-left font-medium">School</th>
                  <th className="p-3 text-left font-medium">Teacher</th>
                  <th className="p-3 text-left font-medium">Students</th>
                  <th className="p-3 text-left font-medium">Join link</th>
                  <th className="p-3 text-left font-medium">Actions</th>
                </tr>
              </thead>
              <tbody>
                {classes
                  .slice(
                    (Math.min(page, Math.max(1, Math.ceil(classes.length / pageSize))) - 1) * pageSize,
                    Math.min(page, Math.max(1, Math.ceil(classes.length / pageSize))) * pageSize
                  )
                  .map((klass) => (
                    <tr
                      key={klass.id}
                      className="border-b last:border-0 hover:bg-muted/30 transition-colors"
                    >
                      <td className="p-3 font-medium">{classLabel(klass)}</td>
                      <td className="p-3">{klass.schoolName}</td>
                      <td className="p-3">{klass.teacherName || "—"}</td>
                      <td className="p-3">{klass.studentCount}</td>
                      <td className="p-3">
                        <CopyJoinCode code={klass.joinCode} />
                      </td>
                      <td className="p-3">
                        <div className="flex flex-wrap gap-1">
                          <Button
                            variant="outline"
                            size="sm"
                            onClick={() => setMembersClass(klass)}
                          >
                            Members
                          </Button>
                          <Button
                            variant="outline"
                            size="sm"
                            onClick={() => onViewStudents(klass.id)}
                          >
                            View data
                          </Button>
                          <Button variant="outline" size="sm" onClick={() => openEdit(klass)}>
                            Edit
                          </Button>
                          {canDelete && (
                            <Button
                              variant="outline"
                              size="sm"
                              onClick={() => remove(klass)}
                            >
                              <Trash2 className="h-4 w-4" />
                            </Button>
                          )}
                        </div>
                      </td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>
          <Pagination
            total={classes.length}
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

      <Dialog open={editOpen} onOpenChange={setEditOpen}>
        <DialogContent className="sm:max-w-md">
          <DialogHeader>
            <DialogTitle>{editing ? "Edit class" : "New class"}</DialogTitle>
          </DialogHeader>
          <div className="space-y-3">
            <div className="space-y-1">
              <Label htmlFor="class-name">Class name</Label>
              <Input
                id="class-name"
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="e.g. 4A"
              />
            </div>
            <div className="space-y-1">
              <Label htmlFor="class-form">Form (optional)</Label>
              <Input
                id="class-form"
                value={form}
                onChange={(e) => setForm(e.target.value)}
                placeholder="e.g. Form 4"
              />
            </div>
            {viewer.role === "super-admin" && !editing && (
              <div className="space-y-1">
                <Label>School</Label>
                <Select
                  value={schoolId}
                  items={{ none: "No school", ...Object.fromEntries(schools.map((s) => [s.id, s.name] as const)) }}
                  onValueChange={(v) => setSchoolId(v ?? "none")}
                >
                  <SelectTrigger size="sm" className="w-full">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="none">No school</SelectItem>
                    {schools.map((s) => (
                      <SelectItem key={s.id} value={s.id}>
                        {s.name}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
            )}
            {viewer.role !== "teacher" && (
              <div className="space-y-1">
                <Label>Teacher</Label>
                <Select
                  value={teacherId}
                  items={{
                    none: "No teacher",
                    ...Object.fromEntries(dialogTeachers.map((t) => [t.id, t.name || t.email || t.id] as const)),
                  }}
                  onValueChange={(v) => setTeacherId(v ?? "none")}
                >
                  <SelectTrigger size="sm" className="w-full">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="none">No teacher</SelectItem>
                    {dialogTeachers.map((t) => (
                      <SelectItem key={t.id} value={t.id}>
                        {t.name || t.email}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
            )}
            <div className="flex justify-end gap-2 pt-2">
              <Button variant="outline" onClick={() => setEditOpen(false)}>
                Cancel
              </Button>
              <Button onClick={save} disabled={saving} className="font-heading">
                Save
              </Button>
            </div>
          </div>
        </DialogContent>
      </Dialog>

      <MembersDialog
        klass={membersClass}
        onClose={() => setMembersClass(null)}
        onChanged={load}
      />
    </div>
  );
}

/** The schools, for the class dialog's picker. Super-admins only: the API answers 403 to everyone else. */
function useSchools(enabled: boolean) {
  const [schools, setSchools] = useState<{ id: string; name: string }[]>([]);
  useEffect(() => {
    if (!enabled) return;
    (async () => {
      const res = await fetch("/api/admin/schools").catch(() => null);
      if (res?.ok) {
        const data = await res.json();
        setSchools((data.schools || []).map((s: { id: string; name: string }) => ({ id: s.id, name: s.name })));
      }
    })();
  }, [enabled]);
  return schools;
}

/** The teachers of the viewer's reach, for the class dialog's picker. */
function useTeachers() {
  const [teachers, setTeachers] = useState<
    { id: string; name: string | null; email: string | null; schoolId: string | null }[]
  >([]);
  useEffect(() => {
    (async () => {
      const res = await fetch("/api/admin/users?role=teacher").catch(() => null);
      if (res?.ok) {
        const data = await res.json();
        setTeachers(
          (data.users || []).map((u: { id: string; name: string | null; email: string | null; schoolId: string | null }) => ({
            id: u.id,
            name: u.name,
            email: u.email,
            schoolId: u.schoolId,
          }))
        );
      }
    })();
  }, []);
  return teachers;
}

export function CopyJoinCode({ code }: { code: string }) {
  const [copied, setCopied] = useState(false);
  const link = typeof window === "undefined" ? `/join/${code}` : `${window.location.origin}/join/${code}`;
  return (
    <button
      type="button"
      className="inline-flex items-center gap-1 text-xs text-muted-foreground hover:text-foreground transition-colors"
      title={`Copy the join link (${link})`}
      onClick={async () => {
        try {
          await navigator.clipboard.writeText(link);
          setCopied(true);
          setTimeout(() => setCopied(false), 1500);
        } catch {
          // A clipboard refusal is not worth a toast here.
        }
      }}
    >
      <Link2 className="h-3 w-3" />
      {copied ? "Copied" : code}
    </button>
  );
}

interface MembersDialogProps {
  klass: ClassInfo | null;
  onClose: () => void;
  /** Refetches the class list after a membership changed. */
  onChanged: () => void;
}

function MembersDialog({ klass, onClose, onChanged }: MembersDialogProps) {
  const [members, setMembers] = useState<ClassMemberInfo[]>([]);
  const [available, setAvailable] = useState<ManagedStudent[]>([]);
  const [search, setSearch] = useState("");
  const [picked, setPicked] = useState<string>("none");

  const load = useCallback(async () => {
    if (!klass) return;
    const [membersRes, availableRes] = await Promise.all([
      fetch(`/api/admin/classes/${klass.id}/members`),
      fetch(`/api/admin/classes/${klass.id}/available-students`),
    ]);
    if (membersRes.ok) {
      const data = await membersRes.json();
      setMembers(data.members || []);
    }
    if (availableRes.ok) {
      const data = await availableRes.json();
      setAvailable(data.students || []);
    }
  }, [klass]);

  const initialDialogLoad = useRef(true);
  useEffect(() => {
    if (initialDialogLoad.current) {
      initialDialogLoad.current = false;
      setSearch("");
      setPicked("none");
      load();
    } else {
      load();
    }
  }, [load]);

  const filtered = search.trim()
    ? available.filter(
        (s) =>
          (s.name ?? "").toLowerCase().includes(search.trim().toLowerCase()) ||
          (s.email ?? "").toLowerCase().includes(search.trim().toLowerCase())
      )
    : available;

  async function add(studentId: string) {
    if (!klass || studentId === "none") return;
    const res = await fetch(`/api/admin/classes/${klass.id}/members`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ studentIds: [studentId] }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      toast.error(data.error || "Failed to add the student.");
      return;
    }
    toast.success("Student added to the class.");
    setPicked("none");
    await load();
    onChanged();
  }

  async function remove(studentId: string, studentName: string | null) {
    if (!klass) return;
    if (!confirm(`Remove ${studentName || "this student"} from ${klass.name}?`)) return;
    const res = await fetch(
      `/api/admin/classes/${klass.id}/members?studentId=${studentId}`,
      { method: "DELETE" }
    );
    if (!res.ok) {
      toast.error("Failed to remove the student.");
      return;
    }
    toast.success("Student removed from the class.");
    await load();
    onChanged();
  }

  return (
    <Dialog open={!!klass} onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="sm:max-w-lg max-h-[85vh] overflow-y-auto">
        <DialogHeader>
          <DialogTitle>Members of {klass?.name}</DialogTitle>
        </DialogHeader>
        <p className="text-xs text-muted-foreground -mt-1">
          Students may belong to more than one class.
        </p>

        <div className="space-y-1">
          <Label>Add a student</Label>
          <div className="flex gap-2">
            <div className="relative flex-1">
              <Search className="absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-muted-foreground" />
              <Input
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Search students of this school..."
                className="pl-9"
              />
            </div>
            <Select
              value={picked}
              items={{
                none: filtered.length === 0 ? "No students to add" : `${filtered.length} available`,
                ...Object.fromEntries(
                  filtered.slice(0, 50).map((s) => [s.id, s.name || s.email || s.id] as const)
                ),
              }}
              onValueChange={(v) => add(v ?? "none")}
            >
              <SelectTrigger size="sm" className="w-[180px]">
                <SelectValue placeholder="Pick and add" />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="none" disabled>
                  {filtered.length === 0 ? "No students to add" : `${filtered.length} available`}
                </SelectItem>
                {filtered.slice(0, 50).map((s) => (
                  <SelectItem key={s.id} value={s.id}>
                    {s.name || s.email}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
        </div>

        {klass && (
          <div className="flex items-center justify-between rounded-md border p-2 text-xs">
            <span className="flex items-center gap-1 text-muted-foreground">
              <Link2 className="h-3 w-3" />
              Join link for this class
            </span>
            <span className="flex items-center gap-2">
              <CopyJoinCode code={klass.joinCode} />
              <Button
                variant="ghost"
                size="sm"
                className="h-7 px-2"
                title="New code; the old link stops working"
                onClick={async () => {
                  const res = await fetch(`/api/admin/classes/${klass.id}/join-code`, {
                    method: "POST",
                  });
                  const data = await res.json().catch(() => ({}));
                  if (!res.ok) {
                    toast.error(data.error || "Failed to reset the join code.");
                    return;
                  }
                  toast.success("Join link reset.");
                  onChanged();
                }}
              >
                <RefreshCw className="h-3 w-3" />
              </Button>
            </span>
          </div>
        )}

        <div className="rounded-md border">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b bg-muted/50">
                <th className="p-2 text-left font-medium">Student</th>
                <th className="p-2 text-left font-medium">Joined</th>
                <th className="p-2 text-left font-medium">Actions</th>
              </tr>
            </thead>
            <tbody>
              {members.length === 0 ? (
                <tr>
                  <td colSpan={3} className="p-4 text-center text-muted-foreground">
                    No students in this class yet.
                  </td>
                </tr>
              ) : (
                members.map((m) => (
                  <tr key={m.studentId} className="border-b last:border-0">
                    <td className="p-2">
                      <div className="font-medium">{m.name || "No name"}</div>
                      <div className="text-xs text-muted-foreground">{m.email}</div>
                    </td>
                    <td className="p-2 whitespace-nowrap text-xs text-muted-foreground">
                      {new Date(m.joinedAt).toLocaleDateString("en-HK")}
                    </td>
                    <td className="p-2">
                      <button
                        type="button"
                        className="text-xs text-muted-foreground hover:text-foreground underline underline-offset-2 transition-colors"
                        onClick={() => remove(m.studentId, m.name)}
                      >
                        Remove
                      </button>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </DialogContent>
    </Dialog>
  );
}
