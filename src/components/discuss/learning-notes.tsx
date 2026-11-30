"use client";

import { useCallback, useEffect, useRef } from "react";
import { Lightbulb, MessageCircle, Quote, Volume2 } from "lucide-react";

import { toast } from "sonner";

import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

import { normalizeLearningNotes } from "@/lib/ai/notes-formatter";
import { parseNotesStructure } from "@/lib/ai/notes-structure";
import type { NoteGroup, NoteItem } from "@/lib/ai/notes-structure";
import { useCredits } from "@/hooks/use-credits";
import { htmlToPlainText, speakEnglish } from "@/lib/speak";
import { cn } from "@/lib/utils";
import type { LearningNotes as LearningNotesType } from "@/types";

interface LearningNotesProps {
  notes: LearningNotesType;
}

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

function usePlayText() {
  const { refreshBalance } = useCredits();
  return useCallback(
    async (text: string) => {
      try {
        await speakEnglish(text);
      } catch (err) {
        toast.error(err instanceof Error ? err.message : "Audio playback failed.");
      } finally {
        void refreshBalance();
      }
    },
    [refreshBalance]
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
        className="prose prose-sm max-w-none dark:prose-invert"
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

const SPEAKER_ICON =
  '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M11 4.702a.705.705 0 0 0-1.203-.498L6.413 7.587A1.4 1.4 0 0 1 5.416 8H3a1 1 0 0 0-1 1v6a1 1 0 0 0 1 1h2.416a1.4 1.4 0 0 1 .997.413l3.383 3.384A.705.705 0 0 0 11 19.298z"/><path d="M16 9a5 5 0 0 1 0 6"/><path d="M19.364 18.364a9 9 0 0 0 0-12.728"/></svg>';

const SPEAK_COLUMNS = ["english", "usage example"];

function LanguageTable({ html }: { html: string }) {
  const ref = useRef<HTMLDivElement>(null);
  const play = usePlayText();

  useEffect(() => {
    const root = ref.current;
    if (!root) return;
    root.querySelectorAll("table").forEach((table) => {
      const rows = Array.from(table.querySelectorAll("tr"));
      const headers = Array.from(rows[0]?.children ?? []).map((c) =>
        (c.textContent ?? "").trim().toLowerCase()
      );
      const cols = headers
        .map((h, i) => (SPEAK_COLUMNS.includes(h) ? i : -1))
        .filter((i) => i >= 0);
      rows.slice(1).forEach((row) => {
        cols.forEach((i) => {
          const cell = row.children[i];
          if (!cell || cell.querySelector("button[data-speak]")) return;
          if (!(cell.textContent ?? "").trim()) return;
          const btn = document.createElement("button");
          btn.type = "button";
          btn.dataset.speak = "true";
          btn.setAttribute("aria-label", "Play audio");
          btn.title = "Play audio";
          btn.className =
            "ml-1.5 inline-flex align-middle rounded-full p-1 text-purple-600 transition-colors hover:bg-purple-100 dark:text-purple-300 dark:hover:bg-purple-500/20";
          btn.innerHTML = SPEAKER_ICON;
          cell.appendChild(btn);
        });
      });
    });
  }, [html]);

  const handleClick = (e: React.MouseEvent<HTMLDivElement>) => {
    const btn = (e.target as HTMLElement).closest("button[data-speak]");
    const cell = btn?.closest("td");
    if (!btn || !cell) return;
    const clone = cell.cloneNode(true) as HTMLElement;
    clone.querySelectorAll("button").forEach((b) => b.remove());
    void play(htmlToPlainText(clone.innerHTML));
  };

  return (
    <div
      ref={ref}
      onClick={handleClick}
      className="prose prose-sm max-w-none dark:prose-invert [&_table]:w-full [&_table]:border-collapse [&_th]:bg-indigo-600 [&_th]:text-white [&_th]:px-3 [&_th]:py-2 [&_td]:border [&_td]:border-gray-200 [&_td]:px-3 [&_td]:py-2 [&_tr:nth-child(even)]:bg-gray-50"
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
}

export function LearningNotes({ notes }: LearningNotesProps) {
  const normalized = normalizeLearningNotes(notes);

  return (
    <div className="space-y-4">
      <Card className="bg-gradient-to-br from-indigo-500/10 to-purple-500/10">
        <CardHeader>
          <CardTitle className="text-center text-2xl">
            📚 Study Notes 學習筆記
          </CardTitle>
        </CardHeader>
      </Card>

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

      <Card>
        <CardHeader>
          <CardTitle className="text-purple-600">📖 Language 語言學習</CardTitle>
        </CardHeader>
        <CardContent>
          <LanguageTable html={normalized.language} />
        </CardContent>
      </Card>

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
    </div>
  );
}
