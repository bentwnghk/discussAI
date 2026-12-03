import { NextRequest, NextResponse } from "next/server";
import { generateDialogue } from "@/lib/ai/dialogue-generator";
import { extractPartAText } from "@/lib/ai/prompts";
import { extractTextFromFile } from "@/lib/file-processing";
import { studentIdeasSchema } from "@/lib/ai/schemas";
import type { StudentIdea } from "@/types";
import { auth } from "@/lib/auth";
import { getUserApiKey } from "@/lib/db/user-api-key";
import { deductCredits, refundCredits, refundGeneration, getGenerationCost } from "@/lib/db/credits";
import { mkdir, writeFile } from "fs/promises";
import path from "path";
import { randomUUID } from "crypto";

export const maxDuration = 240;

type ProgressEvent = {
  type: "progress";
  stage: string;
  message: string;
};

type CompleteEvent = {
  type: "complete";
  data: Record<string, unknown>;
};

type ErrorEvent = {
  type: "error";
  message: string;
};

type StreamEvent = ProgressEvent | CompleteEvent | ErrorEvent;

function sendEvent(controller: ReadableStreamDefaultController, event: StreamEvent) {
  const text = `data: ${JSON.stringify(event)}\n\n`;
  controller.enqueue(new TextEncoder().encode(text));
}

export async function POST(req: NextRequest) {
  let generationId: string | undefined;
  let creditsDeducted = false;

  const session = await auth();
  if (!session?.user?.id) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }
  const userId = session.user.id;

  const apiKey = await getUserApiKey(session.user.id);
  const usedOwnApiKey = !!apiKey;

  if (!usedOwnApiKey) {
    const generationCost = getGenerationCost();
    const deduction = await deductCredits(
      userId,
      generationCost,
      "Discussion generation"
    );
    if (!deduction.success) {
      return NextResponse.json(
        {
          error: deduction.error,
          creditsNeeded: generationCost,
          currentBalance: deduction.balance,
        },
        { status: 402 }
      );
    }
    generationId = deduction.transactionId!;
    creditsDeducted = true;
  }

  const formData = await req.formData();
  const inputMethod = formData.get("inputMethod") as string;
  const dialogueMode = (formData.get("dialogueMode") as string) || "Normal";
  const textInput = (formData.get("text") as string) || "";
  const topicLabelOverride = ((formData.get("topicLabel") as string) || "").trim().slice(0, 200);

  let studentIdeas: StudentIdea[] | undefined;
  const rawIdeas = formData.get("studentIdeas");
  if (typeof rawIdeas === "string" && rawIdeas) {
    let parsedIdeas: unknown = null;
    try {
      parsedIdeas = JSON.parse(rawIdeas);
    } catch {}
    const result = studentIdeasSchema.safeParse(parsedIdeas);
    if (!result.success) {
      if (creditsDeducted) {
        await refundCredits(userId, getGenerationCost(), "Refund: invalid student ideas", generationId);
      }
      return NextResponse.json({ error: "Invalid ideas." }, { status: 400 });
    }
    studentIdeas = result.data;
  }

  const stream = new ReadableStream({
    async start(controller) {
      try {
        let fullText = "";
        let topicLabel = "";

        if (inputMethod === "Upload Files") {
          const files: File[] = [];
          formData.getAll("files").forEach((f) => {
            if (f instanceof File) files.push(f);
          });
          const preExtractedTexts = formData.getAll("preExtractedText") as string[];
          const fileNames = formData.getAll("fileName") as string[];

          if (files.length === 0 && preExtractedTexts.length === 0) {
            if (creditsDeducted) {
              await refundCredits(userId!, getGenerationCost(), "Refund: no file uploaded", generationId);
            }
            sendEvent(controller, { type: "error", message: "Please upload at least one file." });
            controller.close();
            return;
          }

          sendEvent(controller, {
            type: "progress",
            stage: "processing_files",
            message: "Extracting text from uploaded file...",
          });

          const allFileNames = [
            ...fileNames.map((n) => n.replace(/\.[^/.]+$/, "")),
          ];
          if (allFileNames.length === 0) {
            allFileNames.push(
              ...files.map((f) => f.name.replace(/\.[^/.]+$/, ""))
            );
          }
          topicLabel = allFileNames.join(", ");
          const texts: string[] = [];
          const tmpDir = path.join(process.cwd(), "tmp", "uploads");
          await mkdir(tmpDir, { recursive: true });

          for (const text of preExtractedTexts) {
            if (text.trim()) texts.push(text.trim());
          }

          const totalFiles = files.length;
          for (let i = 0; i < files.length; i++) {
            const file = files[i];
            if (totalFiles > 1) {
              sendEvent(controller, {
                type: "progress",
                stage: "processing_file",
                message: `Extracting text from file ${i + 1}/${totalFiles}...`,
              });
            }
            const bytes = await file.arrayBuffer();
            const tmpPath = path.join(tmpDir, `${randomUUID()}-${file.name}`);
            await writeFile(tmpPath, Buffer.from(bytes));
            try {
              const text = await extractTextFromFile(tmpPath, apiKey);
              if (text.trim()) texts.push(text);
            } finally {
              const { unlink } = await import("fs/promises");
              await unlink(tmpPath).catch(() => {});
            }
          }

          fullText = texts.join("\n\n");
        } else if (inputMethod === "Enter Topic") {
          if (!textInput.trim()) {
            if (creditsDeducted) {
              await refundCredits(userId!, getGenerationCost(), "Refund: empty topic", generationId);
            }
            sendEvent(controller, { type: "error", message: "Please enter a topic." });
            controller.close();
            return;
          }
          fullText = textInput;
          topicLabel = textInput.trim().slice(0, 80);
          if (textInput.trim().length > 80) topicLabel += "…";
          if (topicLabelOverride) topicLabel = topicLabelOverride;
        } else {
          if (creditsDeducted) {
            await refundCredits(userId!, getGenerationCost(), "Refund: invalid input method", generationId);
          }
          sendEvent(controller, { type: "error", message: "Invalid input method." });
          controller.close();
          return;
        }

        if (!fullText.trim()) {
          if (creditsDeducted) {
            await refundCredits(userId!, getGenerationCost(), "Refund: no text content", generationId);
          }
          sendEvent(controller, { type: "error", message: "No text content to process." });
          controller.close();
          return;
        }

        sendEvent(controller, {
          type: "progress",
          stage: "generating",
          message: "AI is generating discussion transcript and study notes...",
        });

        const mode = dialogueMode as "Normal" | "Deeper";
        const dialogue = await generateDialogue(fullText, mode, apiKey, studentIdeas);

        // Prefer the AI-extracted topic for non-wizard sessions so photo/file
        // uploads aren't titled after generic file names like "image".
        const aiTopic = dialogue.topic?.trim() ?? "";
        if (!topicLabelOverride && aiTopic) {
          topicLabel = aiTopic.slice(0, 200);
        }

        sendEvent(controller, {
          type: "progress",
          stage: "finalizing",
          message: "Finalizing response...",
        });

        const charactersCount = dialogue.dialogue.reduce(
          (sum, item) => sum + item.text.length,
          0
        );
        const ttsCostHKD = (charactersCount / 1_000_000) * 15 * 7.8;

        const title = `Group Discussion - ${topicLabel}`;

        sendEvent(controller, {
          type: "complete",
          data: {
            dialogue: dialogue.dialogue,
            learningNotes: dialogue.learning_notes,
            scratchpad: dialogue.scratchpad,
            charactersCount,
            ttsCostHKD,
            title,
            extractedText: extractPartAText(fullText),
            generationId: generationId || null,
            usedOwnApiKey,
            creditsConsumed: creditsDeducted ? getGenerationCost() : 0,
          },
        });
      } catch (error: unknown) {
        const message =
          error instanceof Error ? error.message : "An error occurred.";
        console.error("Generate error:", error);
        if (userId && creditsDeducted && generationId) {
          await refundGeneration(userId, generationId).catch(() => {});
        } else if (userId && creditsDeducted) {
          await refundCredits(
            userId,
            getGenerationCost(),
            "Refund: generation failed"
          ).catch(() => {});
        }
        sendEvent(controller, { type: "error", message });
      } finally {
        controller.close();
      }
    },
  });

  return new Response(stream, {
    headers: {
      "Content-Type": "text/event-stream",
      "Cache-Control": "no-cache",
      Connection: "keep-alive",
    },
  });
}
