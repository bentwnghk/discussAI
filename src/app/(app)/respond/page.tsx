"use client";

import { useState, useCallback, useRef, useEffect } from "react";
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
import { Dialog, DialogContent, DialogHeader, DialogTitle, DialogDescription } from "@/components/ui/dialog";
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
  RespondResponse,
  VoiceOption,
} from "@/types";
import { Sparkles, FileText, History, User, Loader2 } from "lucide-react";
import { processPdf } from "@/lib/pdf-client";
import { useCredits } from "@/hooks/use-credits";

type SseProgressEvent = {
  type: "progress";
  stage: string;
  message: string;
};

type SseCompleteEvent = {
  type: "complete";
  data: RespondResponse;
};

type SseErrorEvent = {
  type: "error";
  message: string;
};

type SseEvent = SseProgressEvent | SseCompleteEvent | SseErrorEvent;

const STAGE_PROGRESS: Record<string, number> = {
  generating: 20,
  finalizing: 35,
};

const FALLBACK_VOICE_OPTIONS: { value: string; label: string }[] = [
  { value: "nova", label: "Nova" },
  { value: "alloy", label: "Alloy" },
  { value: "fable", label: "Fable" },
  { value: "echo", label: "Echo" },
];

function formatVoiceLabel(voice: string): string {
  return voice
    .replace(/[-_]/g, " ")
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

export default function RespondPage() {
  const router = useRouter();
  const { refreshBalance } = useCredits();

  const [inputMethod, setInputMethod] = useState<InputMethod>("Upload Files");
  const [responseMode, setResponseMode] = useState<DialogueMode>("Normal");
  const [selectedVoice, setSelectedVoice] = useState<VoiceOption>("");
  const [voiceOptions, setVoiceOptions] = useState<
    { value: string; label: string }[]
  >([]);
  const [files, setFiles] = useState<File[]>([]);
  const [topicText, setTopicText] = useState("");
  const [isGenerating, setIsGenerating] = useState(false);
  const [isPreparing, setIsPreparing] = useState(false);
  const [thinkingMode, setThinkingMode] = useState<ThinkingMode>("guided");
  const [wizardData, setWizardData] = useState<WizardPromptsResponse | null>(null);
  const [wizardQuestion, setWizardQuestion] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    fetch("/api/tts")
      .then((res) => (res.ok ? res.json() : Promise.reject(new Error())))
      .then((data: { voices?: string[] }) => {
        if (cancelled) return;
        const voices = data.voices?.length
          ? data.voices
          : FALLBACK_VOICE_OPTIONS.map((opt) => opt.value);
        setVoiceOptions(
          voices.map((v) => ({ value: v, label: formatVoiceLabel(v) }))
        );
        setSelectedVoice(voices[0]);
      })
      .catch(() => {
        if (cancelled) return;
        setVoiceOptions(FALLBACK_VOICE_OPTIONS);
        setSelectedVoice(FALLBACK_VOICE_OPTIONS[0].value);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const [progress, setProgress] = useState(0);
  const [progressLabel, setProgressLabel] = useState("");
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const [generatingStage, setGeneratingStage] = useState<string | null>(null);

  const [questions, setQuestions] = useState<string[] | null>(null);
  const [selectedQuestion, setSelectedQuestion] = useState<string | null>(null);
  const [showQuestionDialog, setShowQuestionDialog] = useState(false);
  const [extractedText, setExtractedText] = useState<string>("");

  const [responseItems, setResponseItems] = useState<DialogueItem[]>([]);
  const [learningNotes, setLearningNotes] = useState<LearningNotesType | null>(null);
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [sessionTitle, setSessionTitle] = useState<string>("");
  const [charactersCount, setCharactersCount] = useState(0);
  const [ttsCostHKD, setTtsCostHKD] = useState(0);
  const [usedOwnApiKey, setUsedOwnApiKey] = useState(false);
  const [creditsConsumed, setCreditsConsumed] = useState(0);
  const [playbackCredits, setPlaybackCredits] = useState(0);
  const [accessCode, setAccessCode] = useState<string | null>(null);
  const [savedSessionId, setSavedSessionId] = useState<string | null>(null);
  const [savedVoice, setSavedVoice] = useState<string | null>(null);
  const [activeContent, setActiveContent] = useState<ActiveContent | null>(null);
  const [expiryDays, setExpiryDays] = useState<number | null>(null);
  const [generatedTimestamp, setGeneratedTimestamp] = useState<string | null>(null);

  const pendingGenerateRef = useRef<{
    text: string;
    question: string | null;
    method: InputMethod;
    mode: DialogueMode;
    voice: VoiceOption;
  } | null>(null);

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

  const handleGenerate = useCallback(async (
    text: string,
    question: string | null,
    method: InputMethod,
    mode: DialogueMode,
    voice: VoiceOption,
    studentIdeas?: StudentIdea[]
  ) => {
    setIsGenerating(true);
    setSavedSessionId(null);
    setActiveContent(null);
    setSavedVoice(voice || null);
    setProgress(5);
    setProgressLabel("Connecting to server...");
    setGeneratingStage(null);

    let generationId: string | null = null;

    try {
      const res = await fetch("/api/respond", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text,
          question,
          responseMode: mode,
          ...(studentIdeas ? { studentIdeas } : {}),
        }),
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

      let data: RespondResponse | null = null;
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
            const pct = STAGE_PROGRESS[event.stage] ?? 20;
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
      setResponseItems(data.response);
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
      const totalLines = data.response.length;
      const audioChunks: ArrayBuffer[] = [];
      let completed = 0;

      try {
        const batchSize = 5;
        for (let i = 0; i < totalLines; i += batchSize) {
          const batch = data.response.slice(i, i + batchSize);
          const promises = batch.map(async (item) => {
            const ttsRes = await fetch("/api/tts", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                text: item.text,
                voice,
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
        uploadForm.append("audio", blob, "response.mp3");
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
            sessionType: "response",
            dialogueMode: mode,
            inputMethod: method,
            inputText: data.extractedText,
            transcript: data.response,
            learningNotes: data.learningNotes,
            audioUrl: savedAudioUrl,
            ttsVoice: voice || null,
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
            `Response generated! Total cost: HK$${data.ttsCostHKD.toFixed(2)}`
          );
        } else {
          toast.success(
            `Response generated! Credits consumed: ${data.creditsConsumed}`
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
  }, [refreshBalance, startElapsedTimer, stopElapsedTimer, router]);

  const startWizard = useCallback(async (text: string, question: string | null) => {
    setProgressLabel("Reading your question...");
    setProgress(60);
    const formData = new FormData();
    formData.append("kind", "response");
    formData.append("inputMethod", "Enter Topic");
    formData.append("text", text);
    if (question) formData.append("question", question);
    const res = await fetch("/api/wizard/prompts", { method: "POST", body: formData });
    const json = await res.json().catch(() => null);
    if (!res.ok || !json) {
      throw new Error(json?.error || "Could not prepare the guided questions.");
    }
    setWizardQuestion(question);
    setWizardData(json as WizardPromptsResponse);
  }, []);

  const handlePrepare = useCallback(async () => {
    if (inputMethod === "Upload Files" && files.length === 0) {
      toast.error("Please upload at least one file.");
      return;
    }
    if (inputMethod === "Enter Topic" && !topicText.trim()) {
      toast.error("Please enter a question.");
      return;
    }

    setIsPreparing(true);
    setProgress(5);
    setProgressLabel("Preparing file...");
    try {
      const formData = new FormData();
      formData.append("inputMethod", inputMethod);
      if (inputMethod === "Enter Topic") {
        formData.append("text", topicText);
      }
      if (inputMethod === "Upload Files") {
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
                result.images.forEach((img) => formData.append("files", img));
              }
            } catch {
              formData.append("files", pdfFile);
            }
          }
        }
      }

      setProgressLabel("Extracting questions...");
      setProgress(10);

      const res = await fetch("/api/respond/prepare", {
        method: "POST",
        body: formData,
      });

      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.error || "Failed to process input.");
      }

      const data = await res.json();
      setExtractedText(data.extractedText);

      if (thinkingMode === "guided" && !(data.questions && data.questions.length > 1)) {
        await startWizard(data.extractedText, null);
      } else if (data.questions && data.questions.length > 1) {
        setQuestions(data.questions);
        setSelectedQuestion(data.questions[0]);
        setShowQuestionDialog(true);
        pendingGenerateRef.current = {
          text: data.extractedText,
          question: null,
          method: inputMethod,
          mode: responseMode,
          voice: selectedVoice,
        };
      } else {
        setQuestions(null);
        setSelectedQuestion(null);
        handleGenerate(data.extractedText, null, inputMethod, responseMode, selectedVoice);
      }
    } catch (error: unknown) {
      const message = error instanceof Error ? error.message : "An error occurred.";
      toast.error(message);
    } finally {
      setIsPreparing(false);
    }
  }, [inputMethod, responseMode, selectedVoice, thinkingMode, files, topicText, handleGenerate, startWizard]);

  const handleQuestionConfirm = useCallback(() => {
    setShowQuestionDialog(false);
    if (selectedQuestion && extractedText) {
      if (thinkingMode === "guided") {
        setIsPreparing(true);
        startWizard(extractedText, selectedQuestion)
          .catch((error: unknown) =>
            toast.error(error instanceof Error ? error.message : "An error occurred.")
          )
          .finally(() => setIsPreparing(false));
        return;
      }
      handleGenerate(extractedText, selectedQuestion, inputMethod, responseMode, selectedVoice);
    }
  }, [selectedQuestion, extractedText, thinkingMode, startWizard, inputMethod, responseMode, selectedVoice, handleGenerate]);

  const handleExportDocx = useCallback(async () => {
    const exportItems = activeContent?.items ?? responseItems;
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
          sessionType: "response",
        }),
      });
      if (!res.ok) throw new Error("Export failed.");
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      const levelSuffix = activeContent && activeContent.level !== "original" ? `-${activeContent.level}` : "";
      a.download = `Mr.NG-DiscussAI-response-${generatedTimestamp || "unknown"}${levelSuffix}.docx`;
      a.click();
      URL.revokeObjectURL(url);
      toast.success("Document downloaded!");
    } catch {
      toast.error("Failed to export document.");
    }
  }, [activeContent, responseItems, learningNotes, sessionTitle, extractedText, accessCode, generatedTimestamp]);

  const audioDownloadBase = generatedTimestamp
    ? `Mr.NG-DiscussAI-response-${generatedTimestamp}`
    : undefined;

  const isBusy = isGenerating || isPreparing;

  return (
    <div className="container mx-auto px-4 py-8 max-w-5xl">
      <div className="space-y-6">
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <User className="size-6" /> Individual Response 個人回應
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-6">
            {wizardData ? (
              <GuidedWizard
                kind="response"
                data={wizardData}
                isGenerating={isGenerating}
                onCancel={() => setWizardData(null)}
                onComplete={(ideas) =>
                  handleGenerate(extractedText, wizardQuestion, inputMethod, responseMode, selectedVoice, ideas)
                }
              />
            ) : (
            <>
            <div>
              <Label className="mb-2 block">
                How would you like to work?
                <br />
                你想用哪種方式進行？
              </Label>
              <ModeToggle value={thinkingMode} onChange={setThinkingMode} disabled={isBusy} />
            </div>

            <div>
              <Label className="mb-2 block">Question 個人回應問題</Label>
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
                  <Label htmlFor="text">Enter Question 輸入個人回應問題</Label>
                </div>
              </RadioGroup>
            </div>

            {inputMethod === "Upload Files" ? (
              <FileUpload files={files} onFilesChange={setFiles} />
            ) : (
              <Textarea
                placeholder="Paste or type your question here..."
                value={topicText}
                onChange={(e) => setTopicText(e.target.value)}
                rows={6}
              />
            )}

            <div>
              <Label className="mb-2 block">Voice 聲音</Label>
              <RadioGroup
                value={selectedVoice}
                onValueChange={(v) => setSelectedVoice(v as VoiceOption)}
                className="flex flex-wrap gap-3"
              >
                {voiceOptions.map((opt) => (
                  <div key={opt.value} className="flex items-center space-x-2">
                    <RadioGroupItem value={opt.value} id={`voice-${opt.value}`} />
                    <Label htmlFor={`voice-${opt.value}`}>{opt.label}</Label>
                  </div>
                ))}
              </RadioGroup>
            </div>

            <div>
              <Label className="mb-2 block">Depth of Response 回應深度</Label>
              <RadioGroup
                value={responseMode}
                onValueChange={(v) => setResponseMode(v as DialogueMode)}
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
                      (More ideas &amp; elaboration 更多意見與闡述)
                    </span>
                  </Label>
                </div>
              </RadioGroup>
            </div>

            <Button
              onClick={() => handlePrepare()}
              disabled={isBusy}
              size="lg"
              className="w-full"
            >
              {isBusy ? (
                <>
                  <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                  {isPreparing ? "Processing..." : "Generating..."}
                </>
              ) : (
                <>
                  <Sparkles className="mr-2 h-4 w-4" />
                  {thinkingMode === "guided" ? "Start Guided Thinking 開始引導思考" : "Generate Response 生成回應"}
                </>
              )}
            </Button>
            </>
            )}

            {isBusy && (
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

        {responseItems.length > 0 && (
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
              sessionType="response"
              items={responseItems}
              learningNotes={learningNotes}
              audioSrc={audioUrl}
              voice={savedVoice}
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
            disabled={isBusy || wizardData !== null}
          >
            <History className="mr-2 h-4 w-4" />
            View History 查看紀錄
          </Button>
        </div>
      </div>

      <Dialog open={showQuestionDialog} onOpenChange={setShowQuestionDialog}>
        <DialogContent className="max-w-lg">
          <DialogHeader>
            <DialogTitle>Multiple Questions Detected</DialogTitle>
            <DialogDescription>
              We found multiple questions in your input. Please select which question you want to generate a response for.
            </DialogDescription>
          </DialogHeader>
          <RadioGroup
            value={selectedQuestion || ""}
            onValueChange={setSelectedQuestion}
            className="space-y-3 max-h-[50vh] overflow-y-auto"
          >
            {questions?.map((q, i) => (
              <div key={i} className="flex items-start space-x-2">
                <RadioGroupItem value={q} id={`q-${i}`} className="mt-1" />
                <Label htmlFor={`q-${i}`} className="text-sm leading-relaxed cursor-pointer">
                  {q}
                </Label>
              </div>
            ))}
          </RadioGroup>
          <div className="flex justify-end gap-2 mt-4">
            <Button variant="outline" onClick={() => setShowQuestionDialog(false)}>
              Cancel
            </Button>
            <Button onClick={handleQuestionConfirm} disabled={!selectedQuestion}>
              <Sparkles className="mr-2 h-4 w-4" />
              Generate Response 生成回應
            </Button>
          </div>
        </DialogContent>
      </Dialog>
    </div>
  );
}
