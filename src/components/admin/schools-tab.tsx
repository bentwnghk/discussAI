"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import { Pencil, Plus, Trash2 } from "lucide-react";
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
import { Pagination } from "@/components/admin-pagination";

interface SchoolInfo {
  id: string;
  name: string;
  domains: string[];
  monthlyCredits: number;
  userCount: number;
  classCount: number;
  createdAt: string;
}

interface SchoolsTabProps {
  /** Jumps to the Users tab, filtered to this school. */
  onViewUsers: (schoolId: string) => void;
}

export function SchoolsTab({ onViewUsers }: SchoolsTabProps) {
  const [schools, setSchools] = useState<SchoolInfo[]>([]);
  const [loading, setLoading] = useState(true);
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(20);

  const [editOpen, setEditOpen] = useState(false);
  const [editing, setEditing] = useState<SchoolInfo | null>(null);
  const [name, setName] = useState("");
  const [domains, setDomains] = useState("");
  const [monthlyCredits, setMonthlyCredits] = useState("0");
  const [saving, setSaving] = useState(false);

  const load = useCallback(async () => {
    try {
      const res = await fetch("/api/admin/schools");
      if (res.ok) {
        const data = await res.json();
        setSchools(data.schools || []);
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
    setDomains("");
    setMonthlyCredits("0");
    setEditOpen(true);
  }

  function openEdit(school: SchoolInfo) {
    setEditing(school);
    setName(school.name);
    setDomains(school.domains.join(", "));
    setMonthlyCredits(String(school.monthlyCredits));
    setEditOpen(true);
  }

  async function save() {
    if (!name.trim()) {
      toast.error("School name is required.");
      return;
    }
    setSaving(true);
    try {
      const payload = {
        name: name.trim(),
        domains: domains
          .split(",")
          .map((d) => d.trim())
          .filter(Boolean),
        monthlyCredits: Number(monthlyCredits) || 0,
      };
      const res = await fetch(
        editing ? `/api/admin/schools/${editing.id}` : "/api/admin/schools",
        {
          method: editing ? "PATCH" : "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        }
      );
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        toast.error(data.error || "Failed to save the school.");
        return;
      }
      toast.success(
        editing
          ? payload.monthlyCredits > (editing?.monthlyCredits ?? 0)
            ? "School updated. Members' credits top up on their next visit."
            : "School updated."
          : "School created."
      );
      setEditOpen(false);
      await load();
    } finally {
      setSaving(false);
    }
  }

  async function remove(school: SchoolInfo) {
    if (
      !confirm(
        `Delete ${school.name}? Its ${school.classCount} class(es) are deleted; its ${school.userCount} user(s) stay but leave the school.`
      )
    )
      return;
    const res = await fetch(`/api/admin/schools/${school.id}`, { method: "DELETE" });
    if (!res.ok) {
      toast.error("Failed to delete the school.");
      return;
    }
    toast.success("School deleted.");
    await load();
  }

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between gap-2">
        <p className="text-sm text-muted-foreground">
          A school lists the email domains that place users in it at sign-in, and
          the monthly credits its members receive on the 1st.
        </p>
        <Button size="sm" onClick={openCreate} className="font-heading">
          <Plus className="mr-1 h-4 w-4" />
          New school
        </Button>
      </div>

      {loading ? (
        <Card>
          <CardContent className="py-8 text-center">
            <p className="text-muted-foreground">Loading schools...</p>
          </CardContent>
        </Card>
      ) : schools.length === 0 ? (
        <Card>
          <CardContent className="py-8 text-center">
            <p className="text-muted-foreground">
              No schools yet. Create one and list its email domains.
            </p>
          </CardContent>
        </Card>
      ) : (
        <>
          <div className="rounded-md border overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b bg-muted/50">
                  <th className="p-3 text-left font-medium">School</th>
                  <th className="p-3 text-left font-medium">Email domains</th>
                  <th className="p-3 text-left font-medium">Monthly credits</th>
                  <th className="p-3 text-left font-medium">Users</th>
                  <th className="p-3 text-left font-medium">Classes</th>
                  <th className="p-3 text-left font-medium">Actions</th>
                </tr>
              </thead>
              <tbody>
                {schools
                  .slice(
                    (Math.min(page, Math.max(1, Math.ceil(schools.length / pageSize))) - 1) * pageSize,
                    Math.min(page, Math.max(1, Math.ceil(schools.length / pageSize))) * pageSize
                  )
                  .map((school) => (
                    <tr
                      key={school.id}
                      className="border-b last:border-0 hover:bg-muted/30 transition-colors"
                    >
                      <td className="p-3 font-medium">{school.name}</td>
                      <td className="p-3 text-xs text-muted-foreground max-w-[280px]">
                        {school.domains.length > 0 ? school.domains.join(", ") : "—"}
                      </td>
                      <td className="p-3 whitespace-nowrap">{school.monthlyCredits}</td>
                      <td className="p-3">{school.userCount}</td>
                      <td className="p-3">{school.classCount}</td>
                      <td className="p-3">
                        <div className="flex flex-wrap gap-1">
                          <Button
                            variant="outline"
                            size="sm"
                            onClick={() => onViewUsers(school.id)}
                          >
                            View users
                          </Button>
                          <Button variant="outline" size="sm" onClick={() => openEdit(school)}>
                            <Pencil className="mr-1 h-3 w-3" />
                            Edit
                          </Button>
                          <Button variant="outline" size="sm" onClick={() => remove(school)}>
                            <Trash2 className="h-4 w-4" />
                          </Button>
                        </div>
                      </td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>
          <Pagination
            total={schools.length}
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
            <DialogTitle>{editing ? "Edit school" : "New school"}</DialogTitle>
          </DialogHeader>
          <div className="space-y-3">
            <div className="space-y-1">
              <Label htmlFor="school-name">School name</Label>
              <Input
                id="school-name"
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="e.g. St. Mary's College"
              />
            </div>
            <div className="space-y-1">
              <Label htmlFor="school-domains">Email domains</Label>
              <Input
                id="school-domains"
                value={domains}
                onChange={(e) => setDomains(e.target.value)}
                placeholder="school.edu.hk, another.sch.edu.hk"
              />
              <p className="text-xs text-muted-foreground">
                Comma-separated. Anyone signing in from these domains joins the
                school. Each domain belongs to one school.
              </p>
            </div>
            <div className="space-y-1">
              <Label htmlFor="school-credits">Monthly credits per member</Label>
              <Input
                id="school-credits"
                type="number"
                min="0"
                step="1"
                value={monthlyCredits}
                onChange={(e) => setMonthlyCredits(e.target.value)}
              />
              <p className="text-xs text-muted-foreground">
                Granted on the 1st of each month on top of nothing else — the
                larger of this and the special-access setting applies. A raise
                tops up members at once; a lowering takes effect next month.
              </p>
            </div>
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
    </div>
  );
}
