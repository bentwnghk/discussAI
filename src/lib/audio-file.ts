import { stat } from "node:fs/promises";
import path from "node:path";
import { AUDIO_TTL_MS } from "@/lib/audio-ttl";
import type { AdjustedVersions, ContentLevel } from "@/types";

export const AUDIO_DIR = path.join(process.cwd(), "tmp", "audio");

/**
 * Whether a stored audio URL (`/api/audio/<name>`) still has its file, within
 * the lifetime `/api/audio` enforces. The database keeps the URL until the
 * cleanup cron clears it, so the URL alone does not say the audio is there.
 */
export async function audioFileAvailable(url: string | null | undefined): Promise<boolean> {
  const name = url?.split("/").pop();
  if (!name || name.includes("..") || name.includes("\\")) return false;
  try {
    const info = await stat(path.join(AUDIO_DIR, name));
    return info.isFile() && Date.now() - info.mtimeMs <= AUDIO_TTL_MS;
  } catch {
    return false;
  }
}

/** The content levels of a session that have no audio file left (only versions that exist are listed). */
export async function levelsWithoutAudio(saved: {
  audioUrl: string | null;
  adjustedVersions: unknown;
}): Promise<ContentLevel[]> {
  const gone: ContentLevel[] = [];
  if (!(await audioFileAvailable(saved.audioUrl))) gone.push("original");
  const versions = (saved.adjustedVersions as AdjustedVersions | null) ?? {};
  for (const level of ["simpler", "advanced"] as const) {
    const version = versions[level];
    if (version && !(await audioFileAvailable(version.audioUrl))) gone.push(level);
  }
  return gone;
}
