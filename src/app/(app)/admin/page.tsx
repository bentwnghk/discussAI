"use client";

import { useEffect, useState, useCallback, useRef, useMemo } from "react";
import dynamic from "next/dynamic";
import { Input } from "@/components/ui/input";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent } from "@/components/ui/card";
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Separator } from "@/components/ui/separator";
import { Tabs, TabsList, TabsTrigger, TabsContent } from "@/components/ui/tabs";
import { AdjustableContent } from "@/components/discuss/adjustable-content";
import { SessionTabs } from "@/components/history/session-tabs";
import { PracticeSkeleton } from "@/components/admin/practice-ui";
import type {
  AdjustedVersions,
  DialogueItem,
  LearningNotes as LearningNotesType,
  PracticeReport,
} from "@/types";
import {
  ArrowUpDown,
  ArrowUp,
  ArrowDown,
  Search,
  Loader2,
  Coins,
  ShieldCheck,
  ShoppingCart,
  LogIn,
  Gamepad2,
} from "lucide-react";
import { Pagination } from "@/components/admin-pagination";
import { formatCredits } from "@/lib/utils";

// The practice report brings the charting library with it, so it is only
// loaded when its tab is opened (or hovered, just before).
const loadPracticeReport = () => import("@/components/admin/practice-report");
const PracticeReportTab = dynamic(loadPracticeReport, { loading: () => <PracticeSkeleton /> });

interface DiscussionRow {
  id: string;
  userName: string | null;
  email: string | null;
  title: string;
  sessionType: string;
  dialogueMode: string;
  createdAt: string;
  usedOwnApiKey: boolean;
  ttsCostHKD: number;
  creditsUsed: number | null;
  adjustmentsCreditsUsed: number;
  playbackCreditsUsed: number;
  practiceCreditsUsed: number;
  lastAdjustedAt: string | null;
}

interface PurchaseRow {
  id: string;
  userName: string | null;
  email: string | null;
  planName: string;
  creditsAmount: number;
  amountHKD: number;
  status: string;
  createdAt: string;
}

interface MonthlyLedgerRow {
  id: string;
  userName: string | null;
  email: string | null;
  type: "monthly_grant" | "monthly_reset";
  /** Credits granted (positive) or discarded at the monthly reset (negative). */
  amount: number;
  monthlyPeriod: string | null;
  description: string | null;
  createdAt: string;
}

/** One row of the admin Purchases table: a Stripe purchase or a monthly credit ledger entry. */
interface AdminPurchaseRow {
  id: string;
  userName: string | null;
  email: string | null;
  /** Package name, or the ledger description for monthly credit rows. */
  label: string;
  credits: number;
  amountHKD: number | null;
  status: string;
  createdAt: string;
  kind: "purchase" | "monthly";
}

interface SignInRow {
  id: string;
  userName: string | null;
  email: string | null;
  provider: string;
  createdAt: string;
}

type DiscussionSortKey = "userName" | "createdAt" | "title" | "dialogueMode";
type PurchaseSortKey = "userName" | "createdAt" | "planName" | "amountHKD";
type SignInSortKey = "userName" | "createdAt";

interface DetailSession {
  id: string;
  title: string;
  dialogueMode: string;
  inputText: string | null;
  transcript: DialogueItem[];
  learningNotes: LearningNotesType;
  audioUrl: string | null;
  audioExpiresAt: string | null;
  accessCode: string | null;
  ttsCostHKD: number;
  usedOwnApiKey: boolean;
  generationCost: number;
  adjustmentsCreditsUsed: number;
  totalCreditsUsed: number;
  lastAdjustedAt: string | null;
  sessionType: string;
  adjustedVersions: AdjustedVersions | null;
  createdAt: string;
}

function formatDateHK(dateStr: string): string {
  return new Date(dateStr).toLocaleString("en-HK", {
    timeZone: "Asia/Hong_Kong",
    year: "numeric",
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function SortIcon({ active, desc }: { active: boolean; desc: boolean }) {
  if (!active) return <ArrowUpDown className="ml-1 h-3 w-3 opacity-50" />;
  return desc ? (
    <ArrowDown className="ml-1 h-3 w-3" />
  ) : (
    <ArrowUp className="ml-1 h-3 w-3" />
  );
}

function SortableTh({
  label,
  sortKey,
  activeSortKey,
  isDesc,
  onSort,
}: {
  label: string;
  sortKey: string;
  activeSortKey: string;
  isDesc: boolean;
  onSort: (key: string) => void;
}) {
  return (
    <th
      className="p-3 text-left font-medium cursor-pointer select-none hover:bg-muted/80 transition-colors"
      onClick={() => onSort(sortKey)}
    >
      <span className="inline-flex items-center">
        {label}
        <SortIcon active={activeSortKey === sortKey} desc={isDesc} />
      </span>
    </th>
  );
}

export default function AdminDashboardPage() {
  const [discussions, setDiscussions] = useState<DiscussionRow[]>([]);
  const [purchases, setPurchases] = useState<PurchaseRow[]>([]);
  const [monthlyLedger, setMonthlyLedger] = useState<MonthlyLedgerRow[]>([]);
  const [signIns, setSignIns] = useState<SignInRow[]>([]);
  const [loading, setLoading] = useState(true);
  const [generationCost, setGenerationCost] = useState(10);
  const [responseCost, setResponseCost] = useState(2);
  const [search, setSearch] = useState("");
  const [dSortBy, setDSortBy] = useState<DiscussionSortKey>("createdAt");
  const [dSortDesc, setDSortDesc] = useState(true);
  const [pSortBy, setPSortBy] = useState<PurchaseSortKey>("createdAt");
  const [pSortDesc, setPSortDesc] = useState(true);
  const [sSortBy, setSSortBy] = useState<SignInSortKey>("createdAt");
  const [sSortDesc, setSSortDesc] = useState(true);
  const [dPage, setDPage] = useState(1);
  const [dPageSize, setDPageSize] = useState(20);
  const [pPage, setPPage] = useState(1);
  const [pPageSize, setPPagesize] = useState(20);
  const [sPage, setSPage] = useState(1);
  const [sPageSize, setSPagesize] = useState(20);
  const [detailId, setDetailId] = useState<string | null>(null);
  const [detailSession, setDetailSession] = useState<DetailSession | null>(
    null
  );
  const [detailLoading, setDetailLoading] = useState(false);
  const [nowMs, setNowMs] = useState(Date.now);
  // Which dashboard tab is open: the Usage and Practice tabs poll while on screen.
  const [activeTab, setActiveTab] = useState("usage");
  // The Practice tab's contents mount the first time it is opened, then stay
  // mounted so its filters survive a switch to another tab.
  const [practiceVisited, setPracticeVisited] = useState(false);
  const [practice, setPractice] = useState<PracticeReport | null>(null);
  const [practiceError, setPracticeError] = useState<string | null>(null);
  const [practiceLoading, setPracticeLoading] = useState(false);
  const [practiceUpdatedAt, setPracticeUpdatedAt] = useState<number | null>(null);
  const initialLoad = useRef(true);

  useEffect(() => {
    const timer = setInterval(() => setNowMs(Date.now()), 60_000);
    return () => clearInterval(timer);
  }, []);

  const toggleDSort = useCallback(
    (key: string) => {
      const k = key as DiscussionSortKey;
      if (dSortBy === k) {
        setDSortDesc((prev) => !prev);
      } else {
        setDSortBy(k);
        setDSortDesc(false);
      }
      setDPage(1);
    },
    [dSortBy]
  );

  const togglePSort = useCallback(
    (key: string) => {
      const k = key as PurchaseSortKey;
      if (pSortBy === k) {
        setPSortDesc((prev) => !prev);
      } else {
        setPSortBy(k);
        setPSortDesc(false);
      }
      setPPage(1);
    },
    [pSortBy]
  );

  const toggleSSort = useCallback(
    (key: string) => {
      const k = key as SignInSortKey;
      if (sSortBy === k) {
        setSSortDesc((prev) => !prev);
      } else {
        setSSortBy(k);
        setSSortDesc(false);
      }
      setSPage(1);
    },
    [sSortBy]
  );

  // The three dashboard lists. Extracted so the Usage tab's polling can
  // re-run just the discussions fetch without reloading the whole dashboard.
  const loadDiscussions = useCallback(async () => {
    try {
      const params = new URLSearchParams({
        sortBy: dSortBy,
        sortOrder: dSortDesc ? "desc" : "asc",
        q: search,
      });
      const res = await fetch(`/api/admin/discussions?${params}`);
      if (res.ok) {
        const data = await res.json();
        setDiscussions(data.discussions || []);
        if (data.generationCost) setGenerationCost(data.generationCost);
        if (data.responseCost) setResponseCost(data.responseCost);
      }
    } catch {}
  }, [dSortBy, dSortDesc, search]);

  const loadPurchases = useCallback(async () => {
    try {
      const params = new URLSearchParams({
        sortBy: pSortBy,
        sortOrder: pSortDesc ? "desc" : "asc",
      });
      const res = await fetch(`/api/admin/purchases?${params}`);
      if (res.ok) {
        const data = await res.json();
        setPurchases(data.purchases || []);
        setMonthlyLedger(data.monthlyLedger || []);
      }
    } catch {}
  }, [pSortBy, pSortDesc]);

  const loadSignIns = useCallback(async () => {
    try {
      const params = new URLSearchParams({
        sortBy: sSortBy,
        sortOrder: sSortDesc ? "desc" : "asc",
      });
      const res = await fetch(`/api/admin/sign-ins?${params}`);
      if (res.ok) {
        const data = await res.json();
        setSignIns(data.signIns || []);
      }
    } catch {}
  }, [sSortBy, sSortDesc]);

  // The practice report: every student's best scores, fetched whole and then
  // filtered and charted in the browser.
  const loadPractice = useCallback(async () => {
    // The request settles before any state is set, so nothing here runs synchronously.
    const res = await fetch("/api/admin/practice").catch(() => null);
    const data: PracticeReport | null =
      res?.ok ? await res.json().catch(() => null) : null;
    if (data && Array.isArray(data.worksheets)) {
      setPractice(data);
      setPracticeError(null);
      setPracticeUpdatedAt(Date.now());
    } else {
      setPracticeError("Couldn't load the practice report.");
    }
    setPracticeLoading(false);
  }, []);

  // A refresh someone is waiting for (the button, or the poll), which shows
  // the spinner; the first load, below, shows the skeleton instead.
  const refreshPractice = useCallback(() => {
    setPracticeLoading(true);
    void loadPractice();
  }, [loadPractice]);

  // Load on mount (all three lists and the practice report, then lift the
  // loading screen) and again whenever a sort or the search changes. The
  // practice report has no server-side sort, so it is not reloaded then.
  useEffect(() => {
    if (initialLoad.current) {
      initialLoad.current = false;
      Promise.all([
        loadDiscussions(),
        loadPurchases(),
        loadSignIns(),
        loadPractice(),
      ]).finally(() => {
        setLoading(false);
      });
    } else {
      loadDiscussions();
      loadPurchases();
      loadSignIns();
    }
  }, [loadDiscussions, loadPurchases, loadSignIns, loadPractice]);

  // Light polling for the Usage and Practice tabs: refresh their data every
  // 30 s while the dashboard is on screen, and once when the admin comes back
  // to the browser tab, so credits spent elsewhere (online practice,
  // listen-aloud, adjustments) and newly saved practice scores show up
  // without a reload.
  useEffect(() => {
    const refresh = () => {
      if (document.visibilityState !== "visible") return;
      if (activeTab === "usage") loadDiscussions();
      if (activeTab === "practice") refreshPractice();
    };
    const timer = setInterval(refresh, 30_000);
    document.addEventListener("visibilitychange", refresh);
    return () => {
      clearInterval(timer);
      document.removeEventListener("visibilitychange", refresh);
    };
  }, [activeTab, loadDiscussions, refreshPractice]);

  const practiceScoreCount = useMemo(
    () =>
      (practice?.worksheets ?? []).reduce(
        (count, worksheet) => count + Object.keys(worksheet.scores).length,
        0
      ),
    [practice]
  );

  const openDetail = useCallback((id: string) => {
    setDetailId(id);
    setDetailLoading(true);
    setDetailSession(null);
  }, []);

  const closeDetail = useCallback(() => {
    setDetailId(null);
    setDetailSession(null);
  }, []);

  useEffect(() => {
    if (!detailId) {
      return;
    }
    let cancelled = false;
    async function loadDetail() {
      try {
        const res = await fetch(`/api/admin/discussions/${detailId}`);
        if (res.ok && !cancelled) {
          const data = await res.json();
          setDetailSession(data);
        }
      } catch {
      } finally {
        if (!cancelled) setDetailLoading(false);
      }
    }
    loadDetail();
    return () => {
      cancelled = true;
    };
  }, [detailId]);

  const getCreditsUsed = useCallback(
    (d: DiscussionRow) =>
      (d.creditsUsed ??
        (d.sessionType === "response" ? responseCost : generationCost)) +
      (d.adjustmentsCreditsUsed ?? 0) +
      (d.playbackCreditsUsed ?? 0) +
      (d.practiceCreditsUsed ?? 0),
    [responseCost, generationCost]
  );

  const discussionCumulative = useMemo(() => {
    const sorted = [...discussions].sort(
      (a, b) => new Date(a.createdAt).getTime() - new Date(b.createdAt).getTime()
    );
    const running = new Map<string, { credits: number; ttsHKD: number }>();
    const result = new Map<string, { credits: number; ttsHKD: number }>();
    for (const d of sorted) {
      const key = d.email || d.userName || "";
      const prev = running.get(key) || { credits: 0, ttsHKD: 0 };
      if (!d.usedOwnApiKey) prev.credits += getCreditsUsed(d);
      prev.ttsHKD += d.ttsCostHKD;
      running.set(key, prev);
      result.set(d.id, { credits: prev.credits, ttsHKD: prev.ttsHKD });
    }
    return result;
  }, [discussions, getCreditsUsed]);

  // Purchases and monthly credit ledger entries, merged and sorted by the
  // selected key (the server sorts each list; the merge happens client-side).
  const purchaseRows = useMemo(() => {
    const rows: AdminPurchaseRow[] = [
      ...purchases.map((p) => ({
        id: p.id,
        userName: p.userName,
        email: p.email,
        label: p.planName,
        credits: p.creditsAmount,
        amountHKD: p.amountHKD,
        status: p.status,
        createdAt: p.createdAt,
        kind: "purchase" as const,
      })),
      ...monthlyLedger.map((m) => ({
        id: m.id,
        userName: m.userName,
        email: m.email,
        label:
          m.description ||
          (m.type === "monthly_grant" ? "Monthly credits" : "Monthly credits expired"),
        credits: m.amount,
        amountHKD: null,
        status: m.type === "monthly_grant" ? "granted" : "expired",
        createdAt: m.createdAt,
        kind: "monthly" as const,
      })),
    ];
    const dir = pSortDesc ? -1 : 1;
    const compare = (a: AdminPurchaseRow, b: AdminPurchaseRow) => {
      switch (pSortBy) {
        case "userName":
          return (a.userName ?? "").localeCompare(b.userName ?? "");
        case "planName":
          return a.label.localeCompare(b.label);
        case "amountHKD":
          // Monthly credit rows carry no payment; they sort as 0.
          return (a.amountHKD ?? 0) - (b.amountHKD ?? 0);
        default:
          return (
            new Date(a.createdAt).getTime() - new Date(b.createdAt).getTime()
          );
      }
    };
    return rows.sort((a, b) => dir * compare(a, b));
  }, [purchases, monthlyLedger, pSortBy, pSortDesc]);

  if (loading) {
    return (
      <div className="container mx-auto px-4 py-8 max-w-7xl">
        <div className="flex items-center justify-center py-20">
          <Loader2 className="h-6 w-6 animate-spin text-muted-foreground" />
          <span className="ml-2 text-muted-foreground">
            Loading dashboard...
          </span>
        </div>
      </div>
    );
  }

  return (
    <div className="container mx-auto px-4 py-8 max-w-7xl">
      <div className="flex items-center gap-3 mb-6">
        <ShieldCheck className="size-6" />
        <h1 className="text-2xl font-bold">Admin Dashboard</h1>
      </div>

      <Tabs
        value={activeTab}
        onValueChange={(value) => {
          setActiveTab(value);
          if (value === "practice") setPracticeVisited(true);
        }}
      >
        {/* The counts give way on a phone so that four tabs fit, and the list
            scrolls on anything narrower still. The wrapper leaves room below it
            for the active tab's underline, and gives that room back, so the
            tabs sit where they did. */}
        <div className="-mb-1.5 max-w-full overflow-x-auto pb-1.5">
          <TabsList>
            <TabsTrigger value="usage" className="gap-1.5 max-sm:gap-1 max-sm:px-1">
              <Coins className="h-4 w-4" />
              Usage
              <Badge variant="secondary" className="ml-1 hidden text-xs sm:inline-flex">
                {discussions.length}
              </Badge>
            </TabsTrigger>
            <TabsTrigger
              value="practice"
              className="gap-1.5 max-sm:gap-1 max-sm:px-1"
              onMouseEnter={loadPracticeReport}
              onFocus={loadPracticeReport}
            >
              <Gamepad2 className="h-4 w-4" />
              Practice
              <Badge variant="secondary" className="ml-1 hidden text-xs sm:inline-flex">
                {practiceScoreCount}
              </Badge>
            </TabsTrigger>
            <TabsTrigger value="purchases" className="gap-1.5 max-sm:gap-1 max-sm:px-1">
              <ShoppingCart className="h-4 w-4" />
              Purchases
              <Badge variant="secondary" className="ml-1 hidden text-xs sm:inline-flex">
                {purchaseRows.length}
              </Badge>
            </TabsTrigger>
            <TabsTrigger value="signins" className="gap-1.5 max-sm:gap-1 max-sm:px-1">
              <LogIn className="h-4 w-4" />
              Sign-ins
              <Badge variant="secondary" className="ml-1 hidden text-xs sm:inline-flex">
                {signIns.length}
              </Badge>
            </TabsTrigger>
          </TabsList>
        </div>

        <TabsContent value="usage" className="mt-4 space-y-4">
          <div className="relative max-w-sm">
            <Search className="absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-muted-foreground" />
            <Input
              type="text"
              placeholder="Search by name, email, title, or mode..."
              value={search}
              onChange={(e) => {
                setSearch(e.target.value);
                setDPage(1);
              }}
              className="pl-9"
            />
          </div>

          {discussions.length === 0 ? (
            <Card>
              <CardContent className="py-8 text-center">
                <p className="text-muted-foreground">
                  {search
                    ? `No discussions match "${search}"`
                    : "No discussion sessions found."}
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
                        activeSortKey={dSortBy}
                        isDesc={dSortDesc}
                        onSort={toggleDSort}
                      />
                      <SortableTh
                        label="Date"
                        sortKey="createdAt"
                        activeSortKey={dSortBy}
                        isDesc={dSortDesc}
                        onSort={toggleDSort}
                      />
                      <SortableTh
                        label="Title"
                        sortKey="title"
                        activeSortKey={dSortBy}
                        isDesc={dSortDesc}
                        onSort={toggleDSort}
                      />
                      <SortableTh
                        label="Mode"
                        sortKey="dialogueMode"
                        activeSortKey={dSortBy}
                        isDesc={dSortDesc}
                        onSort={toggleDSort}
                      />
                      <th className="p-3 text-left font-medium">
                        Credits / Cost
                      </th>
                      <th className="p-3 text-left font-medium">
                        Cumulative
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {discussions
                      .slice(
                        (Math.min(dPage, Math.max(1, Math.ceil(discussions.length / dPageSize))) - 1) * dPageSize,
                        Math.min(dPage, Math.max(1, Math.ceil(discussions.length / dPageSize))) * dPageSize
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
                              onClick={() => openDetail(d.id)}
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
                            {d.ttsCostHKD > 0 && (
                              <div className="text-xs text-muted-foreground mt-0.5">
                                TTS HK${d.ttsCostHKD.toFixed(2)}
                              </div>
                            )}
                          </td>
                          <td className="p-3 whitespace-nowrap text-xs text-muted-foreground">
                            {(() => {
                              const cum = discussionCumulative.get(d.id);
                              if (!cum) return null;
                              const parts: string[] = [];
                              if (cum.credits > 0) parts.push(`${formatCredits(cum.credits)} credits`);
                              if (cum.ttsHKD > 0) parts.push(`HK$${cum.ttsHKD.toFixed(2)}`);
                              return parts.length > 0 ? parts.join(" + ") : "—";
                            })()}
                          </td>
                        </tr>
                      ))}
                  </tbody>
                </table>
              </div>
              <Pagination
                total={discussions.length}
                pageSize={dPageSize}
                currentPage={dPage}
                onPageChange={setDPage}
                onPageSizeChange={(size) => {
                  setDPageSize(size);
                  setDPage(1);
                }}
              />
            </>
          )}
        </TabsContent>

        <TabsContent value="practice" keepMounted className="mt-4">
          {practiceVisited && (
            <PracticeReportTab
              report={practice}
              loading={practiceLoading}
              error={practiceError}
              updatedAt={practiceUpdatedAt}
              onRetry={refreshPractice}
              onOpenSession={openDetail}
            />
          )}
        </TabsContent>

        <TabsContent value="purchases" className="mt-4 space-y-4">
          {purchaseRows.length === 0 ? (
            <Card>
              <CardContent className="py-8 text-center">
                <p className="text-muted-foreground">
                  No purchases or monthly credits found.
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
                        activeSortKey={pSortBy}
                        isDesc={pSortDesc}
                        onSort={togglePSort}
                      />
                      <SortableTh
                        label="Date"
                        sortKey="createdAt"
                        activeSortKey={pSortBy}
                        isDesc={pSortDesc}
                        onSort={togglePSort}
                      />
                      <SortableTh
                        label="Package"
                        sortKey="planName"
                        activeSortKey={pSortBy}
                        isDesc={pSortDesc}
                        onSort={togglePSort}
                      />
                      <SortableTh
                        label="Amount Paid"
                        sortKey="amountHKD"
                        activeSortKey={pSortBy}
                        isDesc={pSortDesc}
                        onSort={togglePSort}
                      />
                      <th className="p-3 text-left font-medium">Credits</th>
                      <th className="p-3 text-left font-medium">Status</th>
                    </tr>
                  </thead>
                  <tbody>
                    {purchaseRows
                      .slice(
                        (Math.min(pPage, Math.max(1, Math.ceil(purchaseRows.length / pPageSize))) - 1) * pPageSize,
                        Math.min(pPage, Math.max(1, Math.ceil(purchaseRows.length / pPageSize))) * pPageSize
                      )
                      .map((row) => (
                        <tr
                          key={row.id}
                          className="border-b last:border-0 hover:bg-muted/30 transition-colors"
                        >
                          <td className="p-3">
                            <div className="font-medium">
                              {row.userName || "Unknown"}
                            </div>
                            <div className="text-xs text-muted-foreground">
                              {row.email}
                            </div>
                          </td>
                          <td className="p-3 whitespace-nowrap">
                            {formatDateHK(row.createdAt)}
                          </td>
                          <td className="p-3">{row.label}</td>
                          <td className="p-3 whitespace-nowrap font-medium">
                            {row.amountHKD !== null
                              ? `HK$${row.amountHKD.toFixed(2)}`
                              : "—"}
                          </td>
                          <td
                            className={`p-3 ${
                              row.kind === "monthly"
                                ? row.credits < 0
                                  ? "text-red-600 dark:text-red-400"
                                  : "text-green-600 dark:text-green-400"
                                : ""
                            }`}
                          >
                            {row.kind === "monthly" && row.credits > 0
                              ? `+${formatCredits(row.credits)}`
                              : formatCredits(row.credits)}
                          </td>
                          <td className="p-3">
                            <Badge
                              variant={
                                row.kind === "monthly"
                                  ? row.status === "granted"
                                    ? "secondary"
                                    : "outline"
                                  : row.status === "completed"
                                    ? "default"
                                    : row.status === "pending"
                                      ? "secondary"
                                      : "destructive"
                              }
                            >
                              {row.status}
                            </Badge>
                          </td>
                        </tr>
                      ))}
                  </tbody>
                </table>
              </div>
              <Pagination
                total={purchaseRows.length}
                pageSize={pPageSize}
                currentPage={pPage}
                onPageChange={setPPage}
                onPageSizeChange={(size) => {
                  setPPagesize(size);
                  setPPage(1);
                }}
              />
            </>
          )}
        </TabsContent>

        <TabsContent value="signins" className="mt-4 space-y-4">
          {signIns.length === 0 ? (
            <Card>
              <CardContent className="py-8 text-center">
                <p className="text-muted-foreground">
                  No sign-in records found.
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
                        activeSortKey={sSortBy}
                        isDesc={sSortDesc}
                        onSort={toggleSSort}
                      />
                      <SortableTh
                        label="Date &amp; Time"
                        sortKey="createdAt"
                        activeSortKey={sSortBy}
                        isDesc={sSortDesc}
                        onSort={toggleSSort}
                      />
                      <th className="p-3 text-left font-medium">Provider</th>
                    </tr>
                  </thead>
                  <tbody>
                    {signIns
                      .slice(
                        (Math.min(sPage, Math.max(1, Math.ceil(signIns.length / sPageSize))) - 1) * sPageSize,
                        Math.min(sPage, Math.max(1, Math.ceil(signIns.length / sPageSize))) * sPageSize
                      )
                      .map((s) => (
                        <tr
                          key={s.id}
                          className="border-b last:border-0 hover:bg-muted/30 transition-colors"
                        >
                          <td className="p-3">
                            <div className="font-medium">
                              {s.userName || "Unknown"}
                            </div>
                            <div className="text-xs text-muted-foreground">
                              {s.email}
                            </div>
                          </td>
                          <td className="p-3 whitespace-nowrap">
                            {formatDateHK(s.createdAt)}
                          </td>
                          <td className="p-3">
                            <Badge variant="secondary">{s.provider}</Badge>
                          </td>
                        </tr>
                      ))}
                  </tbody>
                </table>
              </div>
              <Pagination
                total={signIns.length}
                pageSize={sPageSize}
                currentPage={sPage}
                onPageChange={setSPage}
                onPageSizeChange={(size) => {
                  setSPagesize(size);
                  setSPage(1);
                }}
              />
            </>
          )}
        </TabsContent>
      </Tabs>

      <Dialog
        open={!!detailId}
        onOpenChange={(open) => {
          if (!open) closeDetail();
        }}
      >
        {/* The popup is a grid whose items default to min-width:auto, so a child
            whose content cannot shrink (the study-notes tables) would expand the
            grid track past the screen on a phone in portrait. min-w-0 on every
            child lets the dialog stay at its capped width; the tables scroll
            inside their cards instead (see learning-notes.tsx). */}
        <DialogContent className="[&>*]:min-w-0 sm:max-w-3xl md:max-w-4xl lg:max-w-5xl max-h-[90vh] overflow-y-auto">
          {detailLoading ? (
            <div className="flex items-center justify-center py-12">
              <Loader2 className="h-5 w-5 animate-spin text-muted-foreground" />
              <span className="ml-2 text-muted-foreground">Loading...</span>
            </div>
          ) : detailSession ? (
            <div className="space-y-4">
              <DialogHeader>
                <DialogTitle>{detailSession.title}</DialogTitle>
              </DialogHeader>
              <p className="text-sm text-muted-foreground">
                {new Date(detailSession.lastAdjustedAt ?? detailSession.createdAt).toLocaleString("en-HK", {
                  timeZone: "Asia/Hong_Kong",
                })}
                {" | "}
                {detailSession.usedOwnApiKey
                  ? `HK$${detailSession.ttsCostHKD.toFixed(2)}`
                  : `${formatCredits(detailSession.totalCreditsUsed)} credits`}
              </p>
              <Separator />
              <AdjustableContent
                sessionId={null}
                sessionType={detailSession.sessionType === "response" ? "response" : "discussion"}
                items={detailSession.transcript}
                learningNotes={detailSession.learningNotes}
                audioSrc={detailSession.audioUrl}
                initialVersions={detailSession.adjustedVersions}
                accessCode={detailSession.accessCode}
                expiryDays={
                  detailSession.audioExpiresAt
                    ? (new Date(detailSession.audioExpiresAt).getTime() - nowMs) /
                      (24 * 60 * 60 * 1000)
                    : null
                }
                readOnly
                renderSections={(content) => (
                  <SessionTabs
                    taskText={detailSession.inputText}
                    content={content}
                    stickyClassName="top-0 bg-popover/95 supports-[backdrop-filter]:bg-popover/80"
                  />
                )}
              />
            </div>
          ) : null}
        </DialogContent>
      </Dialog>
    </div>
  );
}
