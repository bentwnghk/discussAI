import { mkdir, rm, utimes, writeFile } from "node:fs/promises";
import path from "node:path";
import { randomUUID } from "node:crypto";
import { afterAll, describe, expect, test } from "vitest";
import { AUDIO_DIR, audioFileAvailable, levelsWithoutAudio } from "@/lib/audio-file";
import { AUDIO_TTL_MS } from "@/lib/audio-ttl";

const written: string[] = [];

async function file(ageMs = 0) {
  const name = `${randomUUID()}.mp3`;
  await mkdir(AUDIO_DIR, { recursive: true });
  const full = path.join(AUDIO_DIR, name);
  await writeFile(full, "mp3");
  const when = new Date(Date.now() - ageMs);
  await utimes(full, when, when);
  written.push(full);
  return `/api/audio/${name}`;
}

afterAll(() => Promise.all(written.map((full) => rm(full, { force: true }))));

describe("audioFileAvailable", () => {
  test("a stored, young file is available", async () => {
    expect(await audioFileAvailable(await file())).toBe(true);
  });

  test("no URL, a missing file, an expired file and an odd name are not", async () => {
    expect(await audioFileAvailable(null)).toBe(false);
    expect(await audioFileAvailable(`/api/audio/${randomUUID()}.mp3`)).toBe(false);
    expect(await audioFileAvailable(await file(AUDIO_TTL_MS + 60_000))).toBe(false);
    expect(await audioFileAvailable("/api/audio/..")).toBe(false);
  });
});

describe("levelsWithoutAudio", () => {
  test("lists the versions that exist but have lost their file", async () => {
    const version = (audioUrl: string | null) => ({ audioUrl });
    expect(
      await levelsWithoutAudio({
        audioUrl: await file(),
        adjustedVersions: { simpler: version(`/api/audio/${randomUUID()}.mp3`) },
      })
    ).toEqual(["simpler"]);
    expect(await levelsWithoutAudio({ audioUrl: null, adjustedVersions: null })).toEqual(["original"]);
  });
});
