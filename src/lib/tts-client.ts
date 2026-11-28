import type { DialogueItem } from "@/types";

export async function synthesizeAudio(
  items: DialogueItem[],
  voice: string | null,
  onProgress?: (completed: number, total: number) => void
): Promise<Blob> {
  const chunks: ArrayBuffer[] = [];
  const batchSize = 5;
  let completed = 0;

  for (let i = 0; i < items.length; i += batchSize) {
    const batch = items.slice(i, i + batchSize);
    const results = await Promise.all(
      batch.map(async (item) => {
        const res = await fetch("/api/tts", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(
            voice ? { text: item.text, voice } : { text: item.text, speaker: item.speaker }
          ),
        });
        if (!res.ok) throw new Error("TTS failed for a line.");
        return res.arrayBuffer();
      })
    );
    chunks.push(...results);
    completed += batch.length;
    onProgress?.(completed, items.length);
  }

  return new Blob(chunks, { type: "audio/mpeg" });
}

export async function uploadAudio(blob: Blob, fileName: string): Promise<string | null> {
  try {
    const form = new FormData();
    form.append("audio", blob, fileName);
    const res = await fetch("/api/upload-audio", { method: "POST", body: form });
    if (!res.ok) return null;
    const { audioUrl } = (await res.json()) as { audioUrl: string };
    return audioUrl;
  } catch {
    return null;
  }
}
