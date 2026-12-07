"use client";

import { useState, type ReactNode } from "react";
import { useSearchParams } from "next/navigation";
import {
  BookOpen,
  ClipboardList,
  FileText,
  Lightbulb,
  MessageCircle,
  Pin,
  type LucideIcon,
} from "lucide-react";

import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import type { ActiveContent } from "@/components/discuss/adjustable-content";
import { LearningNotes } from "@/components/discuss/learning-notes";
import { TranscriptDisplay } from "@/components/discuss/transcript-display";

import { cn } from "@/lib/utils";

type TabId = "task" | "transcript" | "ideas" | "language" | "strategies" | "worksheet";

interface TabDef {
  id: TabId;
  icon: LucideIcon;
  label: string;
  zh: string;
  /** Colours of the tab while it is the open one. */
  active: string;
}

const TABS: TabDef[] = [
  {
    id: "task",
    icon: Pin,
    label: "Task",
    zh: "任務",
    active: "data-active:bg-amber-500 data-active:text-white dark:data-active:bg-amber-500",
  },
  {
    id: "transcript",
    icon: FileText,
    label: "Transcript",
    zh: "逐字稿",
    active: "data-active:bg-sky-600 data-active:text-white dark:data-active:bg-sky-600",
  },
  {
    id: "ideas",
    icon: Lightbulb,
    label: "Ideas",
    zh: "內容要點",
    active: "data-active:bg-indigo-600 data-active:text-white dark:data-active:bg-indigo-600",
  },
  {
    id: "language",
    icon: BookOpen,
    label: "Language",
    zh: "語言學習",
    active: "data-active:bg-purple-600 data-active:text-white dark:data-active:bg-purple-600",
  },
  {
    id: "strategies",
    icon: MessageCircle,
    label: "Strategies",
    zh: "溝通策略",
    active: "data-active:bg-pink-600 data-active:text-white dark:data-active:bg-pink-600",
  },
  {
    id: "worksheet",
    icon: ClipboardList,
    label: "Worksheet",
    zh: "工作紙",
    active: "data-active:bg-emerald-600 data-active:text-white dark:data-active:bg-emerald-600",
  },
];

interface SessionTabsProps {
  taskText?: string | null;
  /** The transcript and notes of the level chosen in Adjust Level. */
  content: ActiveContent | null;
  /** Saved session that listen-aloud charges are attributed to. */
  sessionId?: string | null;
  /** Public /listen access code: playback is charged to the session owner. */
  accessCode?: string | null;
  /** Without it there is no Worksheet tab. */
  worksheet?: ReactNode;
  onPlaybackCharged?: (playbackCreditsUsed: number) => void;
  /** Keep the open tab in `?tab=` (not for tabs inside a dialog, whose page owns the URL). */
  urlSync?: boolean;
  /** Where the tab bar sticks, and how it blends in, e.g. under the site header. */
  stickyClassName?: string;
}

export function SessionTabs({
  taskText = null,
  content,
  sessionId = null,
  accessCode = null,
  worksheet,
  onPlaybackCharged,
  urlSync = false,
  stickyClassName = "top-16 bg-background/95 supports-[backdrop-filter]:bg-background/70",
}: SessionTabsProps) {
  const available = TABS.filter((tab) => {
    if (tab.id === "task") return !!taskText;
    if (tab.id === "worksheet") return !!content && !!worksheet;
    return !!content;
  });

  const searchParams = useSearchParams();
  const requested = urlSync ? searchParams.get("tab") : null;
  const [selected, setSelected] = useState<string | null>(requested);
  // A link may name a tab that this session does not have.
  const value =
    available.find((tab) => tab.id === selected)?.id ?? available[0]?.id ?? null;

  if (!value) return null;

  const select = (next: string) => {
    setSelected(next);
    if (!urlSync) return;
    const params = new URLSearchParams(window.location.search);
    params.set("tab", next);
    window.history.replaceState(null, "", `?${params.toString()}`);
  };

  return (
    <Tabs value={value} onValueChange={(next) => select(String(next))} className="gap-4">
      <div className={cn("sticky z-30 -mx-4 border-b px-4 py-2 backdrop-blur", stickyClassName)}>
        {/* overflow-y-hidden stops the row wiggling vertically on mobile; the
            decorative ::after on each tab is removed because it sticks out
            below the pills and would still create vertical overflow. */}
        <TabsList
          aria-label="Session sections"
          className="h-auto w-full justify-start gap-1.5 overflow-x-auto overflow-y-hidden bg-transparent p-0 [scrollbar-width:none] [&::-webkit-scrollbar]:hidden"
        >
          {available.map(({ id, icon: Icon, label, zh, active }) => (
            <TabsTrigger
              key={id}
              value={id}
              className={cn(
                "h-auto flex-none shrink-0 gap-1.5 rounded-full border-border bg-muted px-3.5 py-2 text-sm [&:after]:content-none",
                active
              )}
            >
              <Icon aria-hidden />
              <span className="font-semibold">{label}</span>
              <span className="hidden text-xs opacity-80 sm:inline">{zh}</span>
            </TabsTrigger>
          ))}
        </TabsList>
      </div>

      {taskText && (
        <TabsContent value="task" keepMounted>
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <Pin className="h-5 w-5" aria-hidden /> Task 任務
              </CardTitle>
            </CardHeader>
            <CardContent>
              <div className="max-h-[60vh] overflow-y-auto rounded-md bg-muted p-4">
                <pre className="whitespace-pre-wrap text-sm leading-relaxed font-sans">
                  {taskText}
                </pre>
              </div>
            </CardContent>
          </Card>
        </TabsContent>
      )}

      {content && (
        <>
          <TabsContent value="transcript" keepMounted>
            <TranscriptDisplay items={content.items} />
          </TabsContent>
          {(["ideas", "language", "strategies"] as const).map((section) => (
            <TabsContent key={section} value={section} keepMounted>
              <LearningNotes
                notes={content.learningNotes}
                section={section}
                sessionId={sessionId}
                accessCode={accessCode}
                onPlaybackCharged={onPlaybackCharged}
              />
            </TabsContent>
          ))}
          {worksheet && (
            <TabsContent value="worksheet" keepMounted>
              {worksheet}
            </TabsContent>
          )}
        </>
      )}
    </Tabs>
  );
}
