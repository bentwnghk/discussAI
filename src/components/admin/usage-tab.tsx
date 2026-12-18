"use client";

import { useState, useCallback, useEffect, useMemo, useRef } from "react";
import { Coins, Search } from "lucide-react";
import { Input } from "@/components/ui/input";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent } from "@/components/ui/card";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Pagination } from "@/components/admin-pagination";
import { SortableTh, formatDateHK } from "@/components/admin/table-ui";
import { formatCredits } from "@/lib/utils";
import type { StaffContext } from "@/lib/db/staff";
import type { ClassInfo } from "@/lib/db/classes";
import type { UsageFocus } from "@/components/admin/dashboard";

interface DiscussionRow {
  id: string;
  userName: string | null;
  email: string | null;
  title: string;
  sessionType: string;
  dialogueMode: string;
  createdAt: string;
  usedOwnApiKey?: boolean;
  ttsCostHKD?: number;
  creditsUsed?: number | null;
  adjustmentsCreditsUsed?: number;
  playbackCreditsUsed?: number;
  practiceCreditsUsed?: number;
  lastAdjustedAt: string | null;
  classList: string;
}

type DiscussionSortKey = "userName" | "createdAt" | "title" | "dialogueMode";

interface UsageTabProps {
  viewer: StaffContext;
  /** A filter another tab asked for (a click-through). Re-applied when it changes. */
  focus?: UsageFocus;
  onOpenSession: (sessionId: string) => void;
}

export function UsageTab({ viewer, focus, onOpenSession }: UsageTabProps) {
  const canFilter = viewer.role !== "teacher";
  const showCosts = viewer.role !== "teacher";

  const [rows, setRows] = useState<DiscussionRow[]>([]);
  const [loading, setLoading] = useState(true);
  // A click-through's filters seed the initial state: the tab unmounts while
  // another tab is active, so it always mounts fresh with the focus in hand —
  // the prop-change branch below only covers updates while mounted.
  const [search, setSearch] = useState(focus?.q ?? "");
  const [classId, setClassId] = useState<string>(focus?.classId ?? "all");
  const [audience, setAudience] = useState<"students" | "teachers">(focus?.audience ?? "students");
  const [schoolId, setSchoolId] = useState<string>("all");
  const [classes, setClasses] = useState<ClassInfo[]>([]);
  const [schools, setSchools] = useState<{ id: string; name: string }[]>([]);
  const [generationCost, setGenerationCost] = useState(10);
  const [responseCost, setResponseCost] = useState(2);
  const [sortBy, setSortBy] = useState<DiscussionSortKey>("createdAt");
  const [sortDesc, setSortDesc] = useState(true);
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(20);

  // Another tab's click-through arriving while mounted (a keepMounted tab,
  // say) is applied while rendering, the React-endorsed way to adjust state
  // when a prop changes. One that arrives before the mount is seeded into the
  // initial state above.
  const [lastFocus, setLastFocus] = useState<UsageFocus | undefined>(focus);
  if (focus !== lastFocus) {
    setLastFocus(focus);
    if (focus) {
      if (focus.classId) setClassId(focus.classId);
      if (focus.audience) setAudience(focus.audience);
      if (focus.q !== undefined) setSearch(focus.q);
      setPage(1);
    }
  }

  // The class picker (and, for a super-admin, the school picker).
  useEffect(() => {
    let cancelled = false;
    (async () => {
      const res = await fetch("/api/admin/classes").catch(() => null);
      if (res?.ok && !cancelled) {
        const data = await res.json();
        setClasses(data.classes || []);
      }
      if (viewer.role === "super-admin") {
        const schoolsRes = await fetch("/api/admin/schools").catch(() => null);
        if (schoolsRes?.ok && !cancelled) {
          const data = await schoolsRes.json();
          setSchools((data.schools || []).map((s: { id: string; name: string }) => ({ id: s.id, name: s.name })));
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [viewer.role]);

  const load = useCallback(async () => {
    const params = new URLSearchParams({
      sortBy,
      sortOrder: sortDesc ? "desc" : "asc",
    });
    if (search) params.set("q", search);
    if (classId !== "all") params.set("classId", classId);
    if (canFilter) params.set("audience", audience);
    if (viewer.role === "super-admin" && schoolId !== "all") params.set("schoolId", schoolId);
    try {
      const res = await fetch(`/api/admin/discussions?${params}`);
      if (res.ok) {
        const data = await res.json();
        setRows(data.discussions || []);
        if (data.generationCost) setGenerationCost(data.generationCost);
        if (data.responseCost) setResponseCost(data.responseCost);
      }
    } catch {
    } finally {
      setLoading(false);
    }
  }, [sortBy, sortDesc, search, classId, audience, schoolId, canFilter, viewer.role]);

  const initialLoad = useRef(true);
  useEffect(() => {
    if (initialLoad.current) {
      initialLoad.current = false;
      load();
    } else {
      load();
    }
  }, [load]);

  const toggleSort = useCallback(
    (key: string) => {
      const k = key as DiscussionSortKey;
      if (sortBy === k) setSortDesc((prev) => !prev);
      else {
        setSortBy(k);
        setSortDesc(false);
      }
      setPage(1);
    },
    [sortBy]
  );

  const getCreditsUsed = useCallback(
    (d: DiscussionRow) =>
      (d.creditsUsed ??
        (d.sessionType === "response" ? responseCost : generationCost)) +
      (d.adjustmentsCreditsUsed ?? 0) +
      (d.playbackCreditsUsed ?? 0) +
      (d.practiceCreditsUsed ?? 0),
    [responseCost, generationCost]
  );

  const cumulative = useMemo(() => {
    const sorted = [...rows].sort(
      (a, b) => new Date(a.createdAt).getTime() - new Date(b.createdAt).getTime()
    );
    const running = new Map<string, { credits: number; ttsHKD: number }>();
    const result = new Map<string, { credits: number; ttsHKD: number }>();
    for (const d of sorted) {
      const key = d.email || d.userName || "";
      const prev = running.get(key) || { credits: 0, ttsHKD: 0 };
      if (!d.usedOwnApiKey) prev.credits += getCreditsUsed(d);
      prev.ttsHKD += d.ttsCostHKD ?? 0;
      running.set(key, prev);
      result.set(d.id, { credits: prev.credits, ttsHKD: prev.ttsHKD });
    }
    return result;
  }, [rows, getCreditsUsed]);

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-2">
        <div className="relative max-w-sm flex-1 min-w-[220px]">
          <Search className="absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-muted-foreground" />
          <Input
            type="text"
            placeholder="Search by name, email, title, or mode..."
            value={search}
            onChange={(e) => {
              setSearch(e.target.value);
              setPage(1);
            }}
            className="pl-9"
          />
        </div>
        {canFilter && (
          <Select
            value={audience}
            onValueChange={(v) => {
              setAudience((v ?? "students") as "students" | "teachers");
              setPage(1);
            }}
          >
            <SelectTrigger size="sm" className="w-[130px]">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="students">Students</SelectItem>
              <SelectItem value="teachers">Teachers</SelectItem>
            </SelectContent>
          </Select>
        )}
        <Select
          value={classId}
          items={{ all: "All Classes", ...Object.fromEntries(classes.map((c) => [c.id, c.name] as const)) }}
          onValueChange={(v) => {
            setClassId(v ?? "all");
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
        {viewer.role === "super-admin" && (
          <Select
            value={schoolId}
            items={{ all: "All Schools", ...Object.fromEntries(schools.map((s) => [s.id, s.name] as const)) }}
            onValueChange={(v) => {
              setSchoolId(v ?? "all");
              setPage(1);
            }}
          >
            <SelectTrigger size="sm" className="w-[170px] max-w-full">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="all">All Schools</SelectItem>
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
            <p className="text-muted-foreground">Loading sessions...</p>
          </CardContent>
        </Card>
      ) : rows.length === 0 ? (
        <Card>
          <CardContent className="py-8 text-center">
            <p className="text-muted-foreground">
              {search
                ? `No sessions match "${search}"`
                : "No sessions found in this view."}
            </p>
          </CardContent>
        </Card>
      ) : (
        <>
          <div className="rounded-md border overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b bg-muted/50">
                  <SortableTh
                    label="User"
                    sortKey="userName"
                    activeSortKey={sortBy}
                    isDesc={sortDesc}
                    onSort={toggleSort}
                  />
                  <SortableTh
                    label="Date"
                    sortKey="createdAt"
                    activeSortKey={sortBy}
                    isDesc={sortDesc}
                    onSort={toggleSort}
                  />
                  <SortableTh
                    label="Title"
                    sortKey="title"
                    activeSortKey={sortBy}
                    isDesc={sortDesc}
                    onSort={toggleSort}
                  />
                  <SortableTh
                    label="Mode"
                    sortKey="dialogueMode"
                    activeSortKey={sortBy}
                    isDesc={sortDesc}
                    onSort={toggleSort}
                  />
                  <th className="p-3 text-left font-medium">Classes</th>
                  {showCosts && (
                    <>
                      <th className="p-3 text-left font-medium">Credits / Cost</th>
                      <th className="p-3 text-left font-medium">Cumulative</th>
                    </>
                  )}
                </tr>
              </thead>
              <tbody>
                {rows
                  .slice(
                    (Math.min(page, Math.max(1, Math.ceil(rows.length / pageSize))) - 1) * pageSize,
                    Math.min(page, Math.max(1, Math.ceil(rows.length / pageSize))) * pageSize
                  )
                  .map((d) => (
                    <tr
                      key={d.id}
                      className="border-b last:border-0 hover:bg-muted/30 transition-colors"
                    >
                      <td className="p-3">
                        <div className="font-medium">
                          {d.userName || "Unknown"}
                        </div>
                        <div className="text-xs text-muted-foreground">
                          {d.email}
                        </div>
                      </td>
                      <td className="p-3 whitespace-nowrap">
                        {formatDateHK(d.lastAdjustedAt ?? d.createdAt)}
                      </td>
                      <td className="p-3 max-w-[300px]">
                        <button
                          type="button"
                          className="text-left hover:underline cursor-pointer break-words"
                          onClick={() => onOpenSession(d.id)}
                        >
                          {d.title}
                        </button>
                      </td>
                      <td className="p-3">
                        <Badge
                          variant={
                            d.dialogueMode === "Deeper"
                              ? "default"
                              : "secondary"
                          }
                        >
                          {d.dialogueMode}
                        </Badge>
                      </td>
                      <td className="p-3 text-xs text-muted-foreground max-w-[160px]">
                        {d.classList || "—"}
                      </td>
                      {showCosts && (
                        <>
                          <td className="p-3 whitespace-nowrap">
                            <div>
                              {d.usedOwnApiKey ? (
                                <span className="text-muted-foreground">
                                  Own key
                                </span>
                              ) : (
                                <Badge variant="outline" className="gap-1">
                                  <Coins className="h-3 w-3" />
                                  {formatCredits(getCreditsUsed(d))} credits
                                </Badge>
                              )}
                            </div>
                            {(d.ttsCostHKD ?? 0) > 0 && (
                              <div className="text-xs text-muted-foreground mt-0.5">
                                TTS HK${d.ttsCostHKD!.toFixed(2)}
                              </div>
                            )}
                          </td>
                          <td className="p-3 whitespace-nowrap text-xs text-muted-foreground">
                            {(() => {
                              const cum = cumulative.get(d.id);
                              if (!cum) return null;
                              const parts: string[] = [];
                              if (cum.credits > 0) parts.push(`${formatCredits(cum.credits)} credits`);
                              if (cum.ttsHKD > 0) parts.push(`HK$${cum.ttsHKD.toFixed(2)}`);
                              return parts.length > 0 ? parts.join(" + ") : "—";
                            })()}
                          </td>
                        </>
                      )}
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>
          <Pagination
            total={rows.length}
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
    </div>
  );
}
