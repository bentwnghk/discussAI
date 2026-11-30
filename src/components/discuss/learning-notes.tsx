"use client";

import { Lightbulb, MessageCircle, Quote } from "lucide-react";

import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

import { normalizeLearningNotes } from "@/lib/ai/notes-formatter";
import { parseNotesStructure } from "@/lib/ai/notes-structure";
import type { NoteGroup, NoteItem } from "@/lib/ai/notes-structure";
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

function Html({ html, className }: { html: string; className?: string }) {
  return (
    <span className={className} dangerouslySetInnerHTML={{ __html: html }} />
  );
}

function NoteItemView({ item, variant }: { item: NoteItem; variant: Variant }) {
  const s = VARIANT_STYLES[variant];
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
        <Html html={item.html} className="[&_em]:not-italic" />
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
          <div
            className="prose prose-sm max-w-none dark:prose-invert [&_table]:w-full [&_table]:border-collapse [&_th]:bg-indigo-600 [&_th]:text-white [&_th]:px-3 [&_th]:py-2 [&_td]:border [&_td]:border-gray-200 [&_td]:px-3 [&_td]:py-2 [&_tr:nth-child(even)]:bg-gray-50"
            dangerouslySetInnerHTML={{ __html: normalized.language }}
          />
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
