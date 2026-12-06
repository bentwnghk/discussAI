"use client";

import { useState, useCallback, useRef } from "react";
import { useRouter } from "next/navigation";
import { toast } from "sonner";
import { formatCredits } from "@/lib/utils";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { RadioGroup, RadioGroupItem } from "@/components/ui/radio-group";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { Progress } from "@/components/ui/progress";
import { Separator } from "@/components/ui/separator";
import { FileUpload } from "@/components/discuss/file-upload";
import { AdjustableContent, type ActiveContent } from "@/components/discuss/adjustable-content";
import { GuidedWizard, ModeToggle, type ThinkingMode } from "@/components/discuss/guided-wizard";
import type {
  StudentIdea,
  WizardPromptsResponse,
  InputMethod,
  DialogueMode,
  DialogueItem,
  LearningNotes as LearningNotesType,
  GenerateResponse,
} from "@/types";
import { Sparkles, FileText, History, Users } from "lucide-react";
import { processPdf } from "@/lib/pdf-client";
import { useCredits } from "@/hooks/use-credits";

type SseProgressEvent = {
  type: "progress";
  stage: string;
  message: string;
};

type SseCompleteEvent = {
  type: "complete";
  data: GenerateResponse;
};

type SseErrorEvent = {
  type: "error";
  message: string;
};

type SseEvent = SseProgressEvent | SseCompleteEvent | SseErrorEvent;

const STAGE_PROGRESS: Record<string, number> = {
  processing_files: 22,
  processing_file: 25,
  generating: 30,
  finalizing: 37,
};

export default function DiscussPage() {
  const router = useRouter();
  const { refreshBalance } = useCredits();
  const [inputMethod, setInputMethod] = useState<InputMethod>("Upload Files");
  const [dialogueMode, setDialogueMode] = useState<DialogueMode>("Normal");
  const [files, setFiles] = useState<File[]>([]);
  const [topicText, setTopicText] = useState("");
  const [isGenerating, setIsGenerating] = useState(false);
  const [thinkingMode, setThinkingMode] = useState<ThinkingMode>("guided");
  const [isPreparingWizard, setIsPreparingWizard] = useState(false);
  const [wizardData, setWizardData] = useState<WizardPromptsResponse | null>(null);
  const [progress, setProgress] = useState(0);
  const [progressLabel, setProgressLabel] = useState("");
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const [generatingStage, setGeneratingStage] = useState<string | null>(null);

  const [dialogueItems, setDialogueItems] = useState<DialogueItem[]>([]);
  const [learningNotes, setLearningNotes] = useState<LearningNotesType | null>(
    null
  );
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [sessionTitle, setSessionTitle] = useState<string>("");
  const [charactersCount, setCharactersCount] = useState(0);
  const [ttsCostHKD, setTtsCostHKD] = useState(0);
  const [extractedText, setExtractedText] = useState<string | null>(null);
  const [usedOwnApiKey, setUsedOwnApiKey] = useState(false);
  const [creditsConsumed, setCreditsConsumed] = useState(0);
  const [playbackCredits, setPlaybackCredits] = useState(0);
  const [accessCode, setAccessCode] = useState<string | null>(null);
  const [savedSessionId, setSavedSessionId] = useState<string | null>(null);
  const [activeContent, setActiveContent] = useState<ActiveContent | null>(null);
  const [expiryDays, setExpiryDays] = useState<number | null>(null);
  const [generatedTimestamp, setGeneratedTimestamp] = useState<string | null>(null);

  const elapsedTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);

  const startElapsedTimer = useCallback(() => {
    setElapsedSeconds(0);
    elapsedTimerRef.current = setInterval(() => {
      setElapsedSeconds((s) => s + 1);
    }, 1000);
  }, []);

  const stopElapsedTimer = useCallback(() => {
    if (elapsedTimerRef.current) {
      clearInterval(elapsedTimerRef.current);
      elapsedTimerRef.current = null;
    }
    setElapsedSeconds(0);
  }, []);

  const handleGenerate = useCallback(async (studentIdeas?: StudentIdea[]) => {
    if (
      !studentIdeas &&
      inputMethod === "Upload Files" &&
      files.length === 0
    ) {
      toast.error("Please upload at least one file.");
      return;
    }
    if (!studentIdeas && inputMethod === "Enter Topic" && !topicText.trim()) {
      toast.error("Please enter a topic.");
      return;
    }

    setIsGenerating(true);
    setSavedSessionId(null);
    setActiveContent(null);
    setProgress(5);
    setProgressLabel("Preparing file...");
    setGeneratingStage(null);

    let generationId: string | null = null;

    try {
      const formData = new FormData();
      formData.append("dialogueMode", dialogueMode);
      if (studentIdeas && wizardData) {
        formData.append("inputMethod", "Enter Topic");
        formData.append("text", wizardData.extractedText);
        formData.append("topicLabel", wizardData.topic);
        formData.append("studentIdeas", JSON.stringify(studentIdeas));
      } else if (inputMethod === "Enter Topic") {
        formData.append("inputMethod", inputMethod);
        formData.append("text", topicText);
      } else {
        formData.append("inputMethod", inputMethod);
      }
      if (!studentIdeas && inputMethod === "Upload Files") {
        const pdfFiles = files.filter(
          (f) =>
            f.type === "application/pdf" ||
            f.name.toLowerCase().endsWith(".pdf")
        );
        const nonPdfFiles = files.filter((f) => !pdfFiles.includes(f));

        nonPdfFiles.forEach((f) => formData.append("files", f));

        if (pdfFiles.length > 0) {
          setProgressLabel("Processing PDF pages...");
          setProgress(8);
          for (const pdfFile of pdfFiles) {
            try {
              const result = await processPdf(pdfFile);
              formData.append("fileName", result.fileName);
              if (result.text) {
                formData.append("preExtractedText", result.text);
              } else {
                result.images.forEach((img) =>
                  formData.append("files", img)
                );
              }
            } catch {
              formData.append("files", pdfFile);
            }
          }
        }
      }

      setProgressLabel("Connecting to server...");
      setProgress(20);

      const res = await fetch("/api/generate", {
        method: "POST",
        body: formData,
      });

      if (!res.ok) {
        let errorMsg = "Generation failed.";
        try {
          const err = await res.json();
          if (res.status === 402) {
            throw new Error(
              `Insufficient credits. You need ${err.creditsNeeded} credits but have ${err.currentBalance}. Go to Credits page to purchase more.`
            );
          }
          errorMsg = err.error || errorMsg;
        } catch (jsonError) {
          if (
            jsonError instanceof Error &&
            jsonError.message.startsWith("Insufficient credits")
          ) {
            throw jsonError;
          }
          errorMsg =
            "Server returned an unexpected response. Your credits will be refunded if they were deducted.";
        }
        throw new Error(errorMsg);
      }

      startElapsedTimer();

      let data: GenerateResponse | null = null;
      const reader = res.body!.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() || "";

        for (const line of lines) {
          if (!line.startsWith("data: ")) continue;
          const event: SseEvent = JSON.parse(line.slice(6));

          if (event.type === "progress") {
            const pct = STAGE_PROGRESS[event.stage] ?? 25;
            setProgress(pct);
            setProgressLabel(event.message);
            setGeneratingStage(event.stage);
          } else if (event.type === "complete") {
            data = event.data;
          } else if (event.type === "error") {
            stopElapsedTimer();
            throw new Error(event.message);
          }
        }
      }

      stopElapsedTimer();

      if (!data) {
        throw new Error("Server returned an incomplete response.");
      }

      generationId = data.generationId ?? null;
      setDialogueItems(data.dialogue);
      setLearningNotes(data.learningNotes);
      setSessionTitle(data.title);
      setCharactersCount(data.charactersCount);
      setTtsCostHKD(data.ttsCostHKD);
      setExtractedText(data.extractedText);
      setUsedOwnApiKey(data.usedOwnApiKey);
      setCreditsConsumed(data.creditsConsumed);
      setPlaybackCredits(0);

      if (!data.usedOwnApiKey) {
        refreshBalance();
      }

      setProgressLabel("Generating audio...");
      setProgress(40);

      let audioFailed = false;
      const totalLines = data.dialogue.length;
      const audioChunks: ArrayBuffer[] = [];
      let completed = 0;

      try {
        const batchSize = 5;
        for (let i = 0; i < totalLines; i += batchSize) {
          const batch = data.dialogue.slice(i, i + batchSize);
          const promises = batch.map(async (item) => {
            const ttsRes = await fetch("/api/tts", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                text: item.text,
                speaker: item.speaker,
              }),
            });
            if (!ttsRes.ok) throw new Error("TTS failed for a line.");
            return ttsRes.arrayBuffer();
          });

          const results = await Promise.all(promises);
          audioChunks.push(...results);
          completed += batch.length;
          const pct = 40 + Math.round((completed / totalLines) * 50);
          setProgress(pct);
          setProgressLabel(`Generating audio ${completed}/${totalLines}...`);
        }
      } catch {
        audioFailed = true;
      }

      if (audioFailed) {
        if (generationId) {
          await fetch("/api/credits/refund", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ generationId }),
          }).catch(() => {});
        }
        refreshBalance();
        throw new Error("Audio generation failed. Your credits have been refunded.");
      }

      const totalLength = audioChunks.reduce(
        (sum, chunk) => sum + chunk.byteLength,
        0
      );
      const combined = new Uint8Array(totalLength);
      let offset = 0;
      for (const chunk of audioChunks) {
        combined.set(new Uint8Array(chunk), offset);
        offset += chunk.byteLength;
      }

      const blob = new Blob([combined], { type: "audio/mpeg" });
      const objectUrl = URL.createObjectURL(blob);
      setAudioUrl(objectUrl);

      setProgressLabel("Saving session...");
      setProgress(95);

      let savedAudioUrl: string | null = null;
      try {
        const uploadForm = new FormData();
        uploadForm.append("audio", blob, "discussion.mp3");
        const uploadRes = await fetch("/api/upload-audio", {
          method: "POST",
          body: uploadForm,
        });
        if (uploadRes.ok) {
          const { audioUrl: serverUrl } = await uploadRes.json();
          savedAudioUrl = serverUrl;
        }
      } catch {
        console.warn("Audio upload failed, session will be saved without audio.");
      }

      try {
        const saveRes = await fetch("/api/history", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            title: data.title,
            sessionType: "discussion",
            dialogueMode,
            inputMethod,
            inputText: data.extractedText,
            transcript: data.dialogue,
            learningNotes: data.learningNotes,
            audioUrl: savedAudioUrl,
            charactersCount: data.charactersCount,
            ttsCostHKD: data.ttsCostHKD,
            usedOwnApiKey: data.usedOwnApiKey,
            creditsUsed: data.creditsConsumed,
          }),
        });
        if (!saveRes.ok) {
          throw new Error("Failed to save session.");
        }
        const saved = await saveRes.json();
        if (!saved?.id) {
          throw new Error("Failed to save session.");
        }
        setSavedSessionId(saved.id);
        if (saved.accessCode) setAccessCode(saved.accessCode);
        if (saved.audioExpiresAt) {
          setExpiryDays((new Date(saved.audioExpiresAt).getTime() - Date.now()) / (24 * 60 * 60 * 1000));
        }
        if (saved.createdAt) {
          setGeneratedTimestamp(new Date(saved.createdAt).toLocaleString("en-HK", { timeZone: "Asia/Hong_Kong" }).replace(/[/:, ]/g, "-"));
        }

        setProgress(100);
        setProgressLabel("Done!");
        setWizardData(null);
        if (data.usedOwnApiKey) {
          toast.success(
            `Discussion generated! Total cost: HK$${data.ttsCostHKD.toFixed(2)}`
          );
        } else {
          toast.success(
            `Discussion generated! Credits consumed: ${data.creditsConsumed}`
          );
        }

        // Continue on the saved session's own history page.
        router.push(`/history/${saved.id}`);
        return;
      } catch {
        if (generationId) {
          await fetch("/api/credits/refund", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ generationId }),
          }).catch(() => {});
        }
        refreshBalance();
        toast.warning("Failed to save session. Your credits have been refunded.");
        return;
      }
    } catch (error: unknown) {
      stopElapsedTimer();
      const message =
        error instanceof Error ? error.message : "An error occurred.";
      toast.error(message);

      if (generationId) {
        await fetch("/api/credits/refund", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ generationId }),
        }).catch(() => {});
      } else {
        await fetch("/api/credits/refund", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ refundLast: true }),
        }).catch(() => {});
      }
      refreshBalance();
    } finally {
      stopElapsedTimer();
      setIsGenerating(false);
    }
  }, [inputMethod, dialogueMode, files, topicText, wizardData, refreshBalance, startElapsedTimer, stopElapsedTimer, router]);

  const handleStartWizard = useCallback(async () => {
    if (inputMethod === "Upload Files" && files.length === 0) {
      toast.error("Please upload at least one file.");
      return;
    }
    if (inputMethod === "Enter Topic" && !topicText.trim()) {
      toast.error("Please enter a topic.");
      return;
    }

    setIsPreparingWizard(true);
    try {
      const formData = new FormData();
      formData.append("kind", "discussion");
      formData.append("inputMethod", inputMethod);
      if (inputMethod === "Enter Topic") {
        formData.append("text", topicText);
      } else {
        for (const f of files) {
          const isPdf =
            f.type === "application/pdf" || f.name.toLowerCase().endsWith(".pdf");
          if (!isPdf) {
            formData.append("files", f);
            continue;
          }
          try {
            const result = await processPdf(f);
            formData.append("fileName", result.fileName);
            if (result.text) {
              formData.append("preExtractedText", result.text);
            } else {
              result.images.forEach((img) => formData.append("files", img));
            }
          } catch {
            formData.append("files", f);
          }
        }
      }

      const res = await fetch("/api/wizard/prompts", { method: "POST", body: formData });
      const json = await res.json().catch(() => null);
      if (!res.ok || !json) {
        throw new Error(json?.error || "Could not prepare the guided questions.");
      }
      setWizardData(json as WizardPromptsResponse);
    } catch (error: unknown) {
      toast.error(error instanceof Error ? error.message : "An error occurred.");
    } finally {
      setIsPreparingWizard(false);
    }
  }, [inputMethod, files, topicText]);

  const handleExportDocx = useCallback(async () => {
    const exportItems = activeContent?.items ?? dialogueItems;
    const exportNotes = activeContent?.learningNotes ?? learningNotes;
    if (!exportItems.length || !exportNotes) return;
    try {
      const res = await fetch("/api/export/docx", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          transcript: exportItems,
          learningNotes: exportNotes,
          title: sessionTitle,
          extractedText,
          accessCode,
        }),
      });
      if (!res.ok) throw new Error("Export failed.");
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      const levelSuffix = activeContent && activeContent.level !== "original" ? `-${activeContent.level}` : "";
      a.download = `Mr.NG-DiscussAI-notes-${generatedTimestamp || "unknown"}${levelSuffix}.docx`;
      a.click();
      URL.revokeObjectURL(url);
      toast.success("Document downloaded!");
    } catch {
      toast.error("Failed to export document.");
    }
  }, [activeContent, dialogueItems, learningNotes, sessionTitle, extractedText, accessCode, generatedTimestamp]);

  const audioDownloadBase = generatedTimestamp
    ? `Mr.NG-DiscussAI-audio-${generatedTimestamp}`
    : undefined;

  return (
    <div className="container mx-auto px-4 py-8 max-w-5xl">
      <div className="space-y-6">
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <Users className="size-6" /> Group Discussion 小組討論
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-6">
            {wizardData ? (
              <GuidedWizard
                kind="discussion"
                data={wizardData}
                isGenerating={isGenerating}
                onCancel={() => setWizardData(null)}
                onComplete={(ideas) => handleGenerate(ideas)}
              />
            ) : (
            <>
            <div>
              <Label className="mb-2 block">
                How would you like to work?
                <br />
                你想用哪種方式進行？
              </Label>
              <ModeToggle value={thinkingMode} onChange={setThinkingMode} disabled={isGenerating || isPreparingWizard} />
            </div>

            <div>
              <Label className="mb-2 block">Topic 討論題目</Label>
              <RadioGroup
                value={inputMethod}
                onValueChange={(v) => setInputMethod(v as InputMethod)}
                className="flex gap-4"
              >
                <div className="flex items-center space-x-2">
                  <RadioGroupItem value="Upload Files" id="upload" />
                  <Label htmlFor="upload">Upload Files 上載檔案</Label>
                </div>
                <div className="flex items-center space-x-2">
                  <RadioGroupItem value="Enter Topic" id="text" />
                  <Label htmlFor="text">Enter Topic 輸入討論題目</Label>
                </div>
              </RadioGroup>
            </div>

            {inputMethod === "Upload Files" ? (
              <FileUpload files={files} onFilesChange={setFiles} />
            ) : (
              <Textarea
                placeholder="Paste or type your discussion topic here..."
                value={topicText}
                onChange={(e) => setTopicText(e.target.value)}
                rows={10}
              />
            )}

            <div>
              <Label className="mb-2 block">Depth of Discussion 討論深度</Label>
              <RadioGroup
                value={dialogueMode}
                onValueChange={(v) => setDialogueMode(v as DialogueMode)}
                className="flex gap-4"
              >
                <div className="flex items-center space-x-2">
                  <RadioGroupItem value="Normal" id="normal" />
                  <Label htmlFor="normal">Normal 正常</Label>
                </div>
                <div className="flex items-center space-x-2">
                  <RadioGroupItem value="Deeper" id="deeper" />
                  <Label htmlFor="deeper">
                    Deeper 更深入
                    <span className="text-xs text-muted-foreground ml-1">
                      (More ideas & elaboration 更多意見與闡述)
                    </span>
                  </Label>
                </div>
              </RadioGroup>
            </div>

            <Button
              onClick={() => (thinkingMode === "guided" ? handleStartWizard() : handleGenerate())}
              disabled={isGenerating || isPreparingWizard}
              size="lg"
              className="w-full"
            >
              {isGenerating ? (
                "Generating..."
              ) : isPreparingWizard ? (
                "Reading your topic..."
              ) : thinkingMode === "guided" ? (
                <>
                  <Sparkles className="mr-2 h-4 w-4" />
                  Start Guided Thinking 開始引導思考
                </>
              ) : (
                <>
                  <Sparkles className="mr-2 h-4 w-4" />
                  Generate Discussion 生成討論
                </>
              )}
            </Button>
            </>
            )}

            {isGenerating && (
              <div className="space-y-2">
                <Progress value={progress} />
                <p className="text-sm text-muted-foreground text-center">
                  {progressLabel}
                  {elapsedSeconds > 0 && generatingStage === "generating" && (
                    <span className="text-muted-foreground/70 ml-1">
                      ({elapsedSeconds}s elapsed)
                    </span>
                  )}
                </p>
              </div>
            )}
          </CardContent>
        </Card>

        {dialogueItems.length > 0 && (
          <>
            <Separator />

            {extractedText && (
              <Card>
                <CardHeader>
                  <CardTitle>📌 Task 任務</CardTitle>
                </CardHeader>
                <CardContent>
                  <div className="max-h-64 overflow-y-auto rounded-md bg-muted p-4">
                    <pre className="whitespace-pre-wrap text-sm leading-relaxed font-sans">
                      {extractedText}
                    </pre>
                  </div>
                </CardContent>
              </Card>
            )}

            <AdjustableContent
              key={savedSessionId ?? "pending"}
              sessionId={isGenerating ? null : savedSessionId}
              sessionType="discussion"
              items={dialogueItems}
              learningNotes={learningNotes}
              audioSrc={audioUrl}
              accessCode={accessCode}
              expiryDays={expiryDays}
              audioDownloadBase={audioDownloadBase}
              onActiveChange={setActiveContent}
              onPlaybackCharged={setPlaybackCredits}
            />

            <div className="flex justify-between items-center">
              <p className="text-sm text-muted-foreground">
                {usedOwnApiKey
                  ? `Cost: HK$${ttsCostHKD.toFixed(2)} | ${charactersCount} characters`
                  : `Credits spent: ${formatCredits(creditsConsumed + playbackCredits)} | ${charactersCount} characters`}
              </p>
              <Button onClick={handleExportDocx} variant="outline">
                <FileText className="mr-2 h-4 w-4" />
                Export to Word
              </Button>
            </div>
          </>
        )}

        <Separator />

        <div className="text-center">
          <Button
            variant="ghost"
            onClick={() => router.push("/history")}
            disabled={isGenerating || isPreparingWizard || wizardData !== null}
          >
            <History className="mr-2 h-4 w-4" />
            View History 查看紀錄
          </Button>
        </div>
      </div>
    </div>
  );
}
