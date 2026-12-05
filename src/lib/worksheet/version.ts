import type {
  AdjustedVersions,
  ContentLevel,
  DialogueItem,
  LearningNotes,
  Worksheets,
} from "@/types";

interface SavedSession {
  transcript: unknown;
  learningNotes: unknown;
  adjustedVersions: unknown;
  worksheets?: unknown;
}

/** The transcript and study notes of one version of a saved session, or null if it does not exist. */
export function resolveVersion(
  saved: SavedSession,
  level: ContentLevel
): { items: DialogueItem[]; learningNotes: LearningNotes } | null {
  if (level === "original") {
    return {
      items: saved.transcript as DialogueItem[],
      learningNotes: saved.learningNotes as LearningNotes,
    };
  }
  const version = (saved.adjustedVersions as AdjustedVersions | null)?.[level];
  return version ? { items: version.transcript, learningNotes: version.learningNotes } : null;
}

export function resolveWorksheet(saved: SavedSession, level: ContentLevel) {
  return (saved.worksheets as Worksheets | null)?.[level] ?? null;
}
