"use client";

import { createContext, useCallback, useContext, useMemo } from "react";
import { BookOpen, Lightbulb, MessageCircle, Quote, Volume2 } from "lucide-react";

import { toast } from "sonner";

import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

import { normalizeLearningNotes } from "@/lib/ai/notes-formatter";
import { parseNotesStructure } from "@/lib/ai/notes-structure";
import type { NoteGroup, NoteItem } from "@/lib/ai/notes-structure";
import { useCredits } from "@/hooks/use-credits";
import { htmlToPlainText, speakEnglish } from "@/lib/speak";
import { addSpeakButtons } from "@/lib/speakable-table";
import { cn } from "@/lib/utils";
import type { LearningNotes as LearningNotesType } from "@/types";

interface LearningNotesProps {
  notes: LearningNotesType;
  /** Saved session the listen-aloud charges are attributed to. */
  sessionId?: string | null;
  /** Public /listen access code: playback is charged to the session owner. */
  accessCode?: string | null;
  onPlaybackCharged?: (playbackCreditsUsed: number) => void;
  /** Render a single part of the notes (default: all three, under a heading). */
  section?: "all" | NotesSection;
}

export type NotesSection = "ideas" | "language" | "strategies";

type Variant = "ideas" | "strategies";

const VARIANT_STYLES: Record<
  Variant,
  { card: string; badge: string; dot: string; example: string; quote: string; zh: string }
> = {
  ideas: {
    card: "border-indigo-200 bg-indigo-50/60 dark:border-indigo-500/30 dark:bg-indigo-500/10",
    badge: "bg-indigo-600 text-white",
    dot: "bg-indigo-500",
    example:
      "border-indigo-300 bg-white dark:border-indigo-400/40 dark:bg-indigo-950/40",
    quote: "text-indigo-400",
    zh: "border-indigo-300 text-slate-600 dark:border-indigo-400/50 dark:text-slate-300",
  },
  strategies: {
    card: "border-pink-200 bg-pink-50/60 dark:border-pink-500/30 dark:bg-pink-500/10",
    badge: "bg-pink-600 text-white",
    dot: "bg-pink-500",
    example:
      "border-pink-300 bg-white dark:border-pink-400/40 dark:bg-pink-950/40",
    quote: "text-pink-400",
    zh: "border-pink-300 text-slate-600 dark:border-pink-400/50 dark:text-slate-300",
  },
};

const SessionContext = createContext<{
  sessionId: string | null;
  accessCode?: string | null;
  onPlaybackCharged?: (playbackCreditsUsed: number) => void;
}>({ sessionId: null });

function usePlayText() {
  const { refreshBalance } = useCredits();
  const { sessionId, accessCode, onPlaybackCharged } = useContext(SessionContext);
  return useCallback(
    async (text: string) => {
      try {
        const { playbackCreditsUsed } = await speakEnglish(text, sessionId, accessCode);
        if (playbackCreditsUsed !== null) onPlaybackCharged?.(playbackCreditsUsed);
      } catch (err) {
        toast.error(err instanceof Error ? err.message : "Audio playback failed.");
      } finally {
        void refreshBalance();
      }
    },
    [refreshBalance, sessionId, accessCode, onPlaybackCharged]
  );
}

function Html({ html, className }: { html: string; className?: string }) {
  return (
    <span className={className} dangerouslySetInnerHTML={{ __html: html }} />
  );
}

function NoteItemView({ item, variant }: { item: NoteItem; variant: Variant }) {
  const s = VARIANT_STYLES[variant];
  const play = usePlayText();
  const indent = item.level > 0 ? { marginLeft: `${item.level * 1.25}rem` } : undefined;

  if (item.kind === "example") {
    return (
      <div
        style={indent}
        className={cn(
          "flex items-start gap-2 rounded-xl border px-3 py-2 text-[15px] font-medium shadow-sm",
          s.example
        )}
      >
        <Quote className={cn("mt-0.5 h-4 w-4 shrink-0", s.quote)} aria-hidden />
        <Html html={item.html} className="flex-1 [&_em]:not-italic" />
        <button
          type="button"
          onClick={() => void play(htmlToPlainText(item.html))}
          className="mt-0.5 shrink-0 rounded-full p-1 text-muted-foreground transition-colors hover:bg-black/5 hover:text-foreground dark:hover:bg-white/10"
          aria-label="Play example audio"
          title="Play audio"
        >
          <Volume2 className="h-4 w-4" aria-hidden />
        </button>
      </div>
    );
  }

  if (item.kind === "zh") {
    return (
      <p
        style={indent}
        className={cn("border-l-2 pl-3 text-sm leading-relaxed", s.zh)}
      >
        <Html html={item.html} />
      </p>
    );
  }

  if (item.kind === "bullet") {
    return (
      <div style={indent} className="flex items-start gap-2 text-[15px] leading-relaxed">
        <span
          className={cn(
            "mt-2 h-2 w-2 shrink-0 rounded-full",
            item.level > 0 ? "bg-transparent ring-2 ring-current opacity-60" : s.dot
          )}
          aria-hidden
        />
        <Html html={item.html} />
      </div>
    );
  }

  return (
    <p style={indent} className="text-[15px] leading-relaxed">
      <Html html={item.html} />
    </p>
  );
}

function GroupCard({
  group,
  index,
  variant,
}: {
  group: NoteGroup;
  index: number;
  variant: Variant;
}) {
  const s = VARIANT_STYLES[variant];
  return (
    <section className={cn("rounded-2xl border p-4 space-y-3", s.card)}>
      {group.title && (
        <header className="flex items-start gap-3">
          <span
            className={cn(
              "flex h-7 w-7 shrink-0 items-center justify-center rounded-full text-sm font-bold",
              s.badge
            )}
            aria-hidden
          >
            {index + 1}
          </span>
          <h3
            className="text-base font-bold leading-snug sm:text-lg"
            dangerouslySetInnerHTML={{ __html: group.title }}
          />
        </header>
      )}
      <div className="space-y-2">
        {group.items.map((item, i) => (
          <NoteItemView key={i} item={item} variant={variant} />
        ))}
      </div>
    </section>
  );
}

function NotesBody({ html, variant }: { html: string; variant: Variant }) {
  const groups = parseNotesStructure(html);
  if (!groups) {
    return (
      <div
        className="prose prose-sm max-w-none overflow-x-auto dark:prose-invert"
        dangerouslySetInnerHTML={{ __html: html }}
      />
    );
  }
  return (
    <div className="space-y-4">
      {groups.map((group, i) => (
        <GroupCard key={i} group={group} index={i} variant={variant} />
      ))}
    </div>
  );
}

/**
 * The play buttons are part of the rendered markup (see `addSpeakButtons`), so
 * they survive re-renders; clicks are handled here for all of them.
 */
function LanguageTable({ html }: { html: string }) {
  const play = usePlayText();
  const markup = useMemo(() => addSpeakButtons(html), [html]);

  const handleClick = (e: React.MouseEvent<HTMLDivElement>) => {
    const btn = (e.target as HTMLElement).closest<HTMLButtonElement>("button[data-speak]");
    const cell = btn?.closest("td, th");
    if (!btn || !cell) return;
    const clone = cell.cloneNode(true) as HTMLElement;
    clone.querySelectorAll("button").forEach((b) => b.remove());
    void play(htmlToPlainText(clone.innerHTML));
  };

  return (
    // overflow-x-auto: the table's own layout never shrinks below its columns'
    // minimum width, so on a narrow screen it scrolls here rather than pushing
    // the whole page (or the dialog it sits in) sideways.
    <div
      onClick={handleClick}
      className="prose prose-sm max-w-none overflow-x-auto dark:prose-invert [&_table]:w-full [&_table]:border-collapse [&_th]:bg-indigo-600 [&_th]:text-white [&_th]:px-3 [&_th]:py-2 [&_td]:border [&_td]:border-gray-200 [&_td]:px-3 [&_td]:py-2 [&_tr:nth-child(even)]:bg-gray-50"
      dangerouslySetInnerHTML={{ __html: markup }}
    />
  );
}

export function LearningNotes({
  notes,
  sessionId = null,
  accessCode = null,
  onPlaybackCharged,
  section = "all",
}: LearningNotesProps) {
  const normalized = normalizeLearningNotes(notes);
  const show = (name: NotesSection) => section === "all" || section === name;

  return (
    <SessionContext.Provider value={{ sessionId, accessCode, onPlaybackCharged }}>
    <div className="space-y-4">
      {section === "all" && (
        <Card className="bg-gradient-to-br from-indigo-500/10 to-purple-500/10">
          <CardHeader>
            <CardTitle className="text-center text-2xl">
              📚 Study Notes 學習筆記
            </CardTitle>
          </CardHeader>
        </Card>
      )}

      {show("ideas") && (
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2 text-indigo-600 dark:text-indigo-400">
            <Lightbulb className="h-5 w-5" aria-hidden /> Ideas 內容要點
          </CardTitle>
        </CardHeader>
        <CardContent>
          <NotesBody html={normalized.ideas} variant="ideas" />
        </CardContent>
      </Card>
      )}

      {show("language") && (
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2 text-purple-600 dark:text-purple-400">
            <BookOpen className="h-5 w-5" aria-hidden /> Language 語言學習
          </CardTitle>
        </CardHeader>
        <CardContent>
          <LanguageTable html={normalized.language} />
        </CardContent>
      </Card>
      )}

      {show("strategies") && (
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2 text-pink-600 dark:text-pink-400">
            <MessageCircle className="h-5 w-5" aria-hidden /> Communication
            Strategies 溝通策略
          </CardTitle>
        </CardHeader>
        <CardContent>
          <NotesBody
            html={normalized.communication_strategies}
            variant="strategies"
          />
        </CardContent>
      </Card>
      )}
    </div>
    </SessionContext.Provider>
  );
}
