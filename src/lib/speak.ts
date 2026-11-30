let currentAudio: HTMLAudioElement | null = null;
let currentUrl: string | null = null;

export function htmlToPlainText(html: string): string {
  const el = document.createElement("div");
  el.innerHTML = html;
  return (el.textContent ?? "")
    .replace(/^[\s"'“”‘’「」『』]+|[\s"'“”‘’「」『』]+$/g, "")
    .replace(/\s+/g, " ")
    .trim();
}

function stopCurrent(): void {
  currentAudio?.pause();
  currentAudio = null;
  if (currentUrl) URL.revokeObjectURL(currentUrl);
  currentUrl = null;
}

/** Plays `text` through the TTS API. Each call is charged by the server (unless the user has their own API key). */
export async function speakEnglish(text: string): Promise<void> {
  const trimmed = text.trim();
  if (!trimmed) return;
  stopCurrent();

  const res = await fetch("/api/tts", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text: trimmed, charge: true }),
  });
  if (!res.ok) {
    const data = (await res.json().catch(() => null)) as { error?: string } | null;
    throw new Error(
      res.status === 402
        ? "Not enough credits to play audio."
        : data?.error || "Audio playback failed."
    );
  }

  stopCurrent();
  const url = URL.createObjectURL(await res.blob());
  const audio = new Audio(url);
  currentAudio = audio;
  currentUrl = url;
  audio.onended = () => {
    if (currentAudio === audio) stopCurrent();
  };
  await audio.play();
}
