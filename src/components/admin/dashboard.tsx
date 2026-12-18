"use client";

import { useEffect, useState, useCallback, useRef } from "react";
import dynamic from "next/dynamic";
import {
  Gamepad2,
  GraduationCap,
  Coins,
  LogIn,
  School,
  ShoppingCart,
  ShieldCheck,
  Users,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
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
import { ClassesTab } from "@/components/admin/classes-tab";
import { UsersTab } from "@/components/admin/users-tab";
import { SchoolsTab } from "@/components/admin/schools-tab";
import { UsageTab } from "@/components/admin/usage-tab";
import { PurchasesTab } from "@/components/admin/purchases-tab";
import { SignInsTab } from "@/components/admin/signins-tab";
import { formatCredits } from "@/lib/utils";
import type { StaffContext } from "@/lib/db/staff";
import type {
  AdjustedVersions,
  DialogueItem,
  LearningNotes as LearningNotesType,
  PracticeReport,
} from "@/types";

const PracticeReportTab = dynamic(
  () => import("@/components/admin/practice-report").then((m) => m.default),
  { loading: () => <PracticeSkeleton /> }
);

/** One session in the shared detail dialog. Cost fields arrive only for admins. */
export interface DetailSession {
  id: string;
  title: string;
  dialogueMode: string;
  inputText: string | null;
  transcript: DialogueItem[];
  learningNotes: LearningNotesType;
  audioUrl: string | null;
  audioExpiresAt: string | null;
  accessCode: string | null;
  ttsCostHKD?: number;
  usedOwnApiKey?: boolean;
  generationCost?: number;
  adjustmentsCreditsUsed?: number;
  totalCreditsUsed?: number;
  lastAdjustedAt: string | null;
  sessionType: string;
  adjustedVersions: AdjustedVersions | null;
  createdAt: string;
  showCosts: boolean;
}

/** What a tab asks the shell to show in the Usage tab, when it jumps there. */
export interface UsageFocus {
  classId?: string;
  q?: string;
  audience?: "students" | "teachers";
}

interface DashboardProps {
  viewer: StaffContext;
}

export function Dashboard({ viewer }: DashboardProps) {
  const isSuperAdmin = viewer.role === "super-admin";
  const isAdmin = viewer.role === "admin";

  const [activeTab, setActiveTab] = useState("usage");
  // The Practice tab's contents mount the first time it is opened, then stay
  // mounted so its filters survive a switch to another tab.
  const [practiceVisited, setPracticeVisited] = useState(false);
  const [practice, setPractice] = useState<PracticeReport | null>(null);
  const [practiceError, setPracticeError] = useState<string | null>(null);
  const [practiceLoading, setPracticeLoading] = useState(false);
  const [practiceUpdatedAt, setPracticeUpdatedAt] = useState<number | null>(null);
  const [practiceScoreCount, setPracticeScoreCount] = useState(0);
  const initialLoad = useRef(true);

  // Click-throughs: a tab can jump to another one with a filter pre-set.
  const [usageFocus, setUsageFocus] = useState<UsageFocus | undefined>();
  const [usersFocus, setUsersFocus] = useState<{ schoolId?: string } | undefined>();

  // The shared session detail dialog, opened from the Usage and Practice tabs.
  const [detailId, setDetailId] = useState<string | null>(null);
  const [detailSession, setDetailSession] = useState<DetailSession | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [nowMs, setNowMs] = useState(Date.now);

  useEffect(() => {
    const timer = setInterval(() => setNowMs(Date.now()), 60_000);
    return () => clearInterval(timer);
  }, []);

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
          setDetailSession(await res.json());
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

  const viewUsage = useCallback((focus: UsageFocus) => {
    setUsageFocus(focus);
    setActiveTab("usage");
  }, []);

  // The practice report: every in-scope student's best scores, fetched whole
  // and then filtered and charted in the browser.
  const loadPractice = useCallback(async () => {
    const res = await fetch("/api/admin/practice").catch(() => null);
    const data: PracticeReport | null =
      res?.ok ? await res.json().catch(() => null) : null;
    if (data && Array.isArray(data.worksheets)) {
      setPractice(data);
      setPracticeError(null);
      setPracticeUpdatedAt(Date.now());
      setPracticeScoreCount(
        data.worksheets.reduce(
          (count, worksheet) => count + Object.keys(worksheet.scores).length,
          0
        )
      );
    } else {
      setPracticeError("Couldn't load the practice report.");
    }
    setPracticeLoading(false);
  }, []);

  const refreshPractice = useCallback(() => {
    setPracticeLoading(true);
    void loadPractice();
  }, [loadPractice]);

  // Load on mount, and poll the Practice tab while it is on screen.
  useEffect(() => {
    if (initialLoad.current) {
      initialLoad.current = false;
      loadPractice();
    }
  }, [loadPractice]);

  useEffect(() => {
    const refresh = () => {
      if (document.visibilityState !== "visible") return;
      if (activeTab === "practice") refreshPractice();
    };
    const timer = setInterval(refresh, 30_000);
    document.addEventListener("visibilitychange", refresh);
    return () => {
      clearInterval(timer);
      document.removeEventListener("visibilitychange", refresh);
    };
  }, [activeTab, refreshPractice]);

  const loadPracticeReport = useCallback(() => {
    // Hovering the tab pre-loads its chunk; opening it loads the report.
    if (practice === null && !practiceLoading) refreshPractice();
  }, [practice, practiceLoading, refreshPractice]);

  return (
    <div className="container mx-auto px-4 py-8 max-w-7xl">
      <div className="flex items-center gap-3 mb-6">
        <ShieldCheck className="size-6" />
        <h1 className="text-2xl font-bold">Dashboard</h1>
        {viewer.schoolName && (
          <Badge variant="secondary" className="ml-1">
            {viewer.schoolName}
          </Badge>
        )}
      </div>

      <Tabs
        value={activeTab}
        onValueChange={(value) => {
          setActiveTab(value);
          if (value === "practice") setPracticeVisited(true);
          // A manual tab switch drops a pending click-through: the jump is
          // one-shot, not a filter that sticks to the tab. (A click-through
          // itself lands here never — viewUsage sets the tab directly.)
          if (value !== "usage") setUsageFocus(undefined);
          if (value !== "users") setUsersFocus(undefined);
        }}
      >
        {/* The tab bar scrolls on a phone: up to seven tabs sit here. */}
        <div className="-mb-1.5 max-w-full overflow-x-auto pb-1.5">
          <TabsList className="max-w-full justify-start overflow-x-auto scrollbar-hide flex-nowrap">
            <TabsTrigger value="classes" className="gap-1.5 max-sm:gap-1 max-sm:px-1">
              <GraduationCap className="h-4 w-4" />
              Classes
            </TabsTrigger>
            {(isSuperAdmin || isAdmin) && (
              <TabsTrigger value="users" className="gap-1.5 max-sm:gap-1 max-sm:px-1">
                <Users className="h-4 w-4" />
                Users
              </TabsTrigger>
            )}
            {isSuperAdmin && (
              <TabsTrigger value="schools" className="gap-1.5 max-sm:gap-1 max-sm:px-1">
                <School className="h-4 w-4" />
                Schools
              </TabsTrigger>
            )}
            <TabsTrigger value="usage" className="gap-1.5 max-sm:gap-1 max-sm:px-1">
              <Coins className="h-4 w-4" />
              Usage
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
            {isSuperAdmin && (
              <TabsTrigger value="purchases" className="gap-1.5 max-sm:gap-1 max-sm:px-1">
                <ShoppingCart className="h-4 w-4" />
                Purchases
              </TabsTrigger>
            )}
            {isSuperAdmin && (
              <TabsTrigger value="signins" className="gap-1.5 max-sm:gap-1 max-sm:px-1">
                <LogIn className="h-4 w-4" />
                Sign-ins
              </TabsTrigger>
            )}
          </TabsList>
        </div>

        <TabsContent value="classes" className="mt-4">
          <ClassesTab
            viewer={viewer}
            onViewStudents={(classId) =>
              viewUsage({ classId, audience: "students" })
            }
          />
        </TabsContent>

        {(isSuperAdmin || isAdmin) && (
          <TabsContent value="users" className="mt-4">
            <UsersTab
              viewer={viewer}
              focus={usersFocus}
              onViewUserData={(user) =>
                viewUsage({
                  q: user.email ?? undefined,
                  audience: user.role === "teacher" ? "teachers" : "students",
                })
              }
            />
          </TabsContent>
        )}

        {isSuperAdmin && (
          <TabsContent value="schools" className="mt-4">
            <SchoolsTab onViewUsers={(schoolId) => {
              setUsageFocus(undefined);
              setUsersFocus({ schoolId });
              setActiveTab("users");
            }} />
          </TabsContent>
        )}

        <TabsContent value="usage" className="mt-4">
          <UsageTab
            viewer={viewer}
            focus={usageFocus}
            onOpenSession={openDetail}
          />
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
              canSeeCosts={viewer.role !== "teacher"}
            />
          )}
        </TabsContent>

        {isSuperAdmin && (
          <TabsContent value="purchases" className="mt-4">
            <PurchasesTab />
          </TabsContent>
        )}

        {isSuperAdmin && (
          <TabsContent value="signins" className="mt-4">
            <SignInsTab />
          </TabsContent>
        )}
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
              <span className="text-muted-foreground">Loading...</span>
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
                {detailSession.showCosts && (
                  <>
                    {" | "}
                    {detailSession.usedOwnApiKey
                      ? `HK$${(detailSession.ttsCostHKD ?? 0).toFixed(2)}`
                      : `${formatCredits(detailSession.totalCreditsUsed ?? 0)} credits`}
                  </>
                )}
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
