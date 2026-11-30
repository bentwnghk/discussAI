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
export async function speakEnglish(
  text: string,
  sessionId?: string | null,
  accessCode?: string | null
): Promise<{ playbackCreditsUsed: number | null }> {
  const trimmed = text.trim();
  if (!trimmed) return { playbackCreditsUsed: null };
  stopCurrent();

  // The public /listen page has no signed-in user; the owner is charged via the access code.
  const res = await fetch(accessCode ? "/api/public/tts" : "/api/tts", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(
      accessCode
        ? { text: trimmed, code: accessCode }
        : { text: trimmed, charge: true, sessionId: sessionId || undefined }
    ),
  });
  if (!res.ok) {
    const data = (await res.json().catch(() => null)) as { error?: string } | null;
    throw new Error(
      res.status === 402
        ? accessCode
          ? "Audio playback is unavailable for this session."
          : "Not enough credits to play audio."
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
  const header = res.headers.get("X-Playback-Credits-Used");
  const used = header === null ? NaN : Number(header);
  await audio.play();
  return { playbackCreditsUsed: Number.isFinite(used) ? used : null };
}
