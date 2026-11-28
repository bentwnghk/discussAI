import { NextRequest, NextResponse } from "next/server";
import { z } from "zod";
import { extractTextFromFile } from "@/lib/file-processing";
import { auth } from "@/lib/auth";
import { getUserApiKey } from "@/lib/db/user-api-key";
import { generateWizardPrompts } from "@/lib/ai/dialogue-generator";
import { extractPartAText } from "@/lib/ai/prompts";
import { mkdir, unlink, writeFile } from "fs/promises";
import path from "path";
import { randomUUID } from "crypto";

export const maxDuration = 120;

const fieldsSchema = z.object({
  kind: z.enum(["discussion", "response"]),
  inputMethod: z.enum(["Upload Files", "Enter Topic"]),
  text: z.string().max(50000).optional(),
  question: z.string().max(10000).optional(),
});

export async function POST(req: NextRequest) {
  try {
    const session = await auth();
    if (!session?.user?.id) {
      return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
    }
    const apiKey = await getUserApiKey(session.user.id);

    const formData = await req.formData();
    const parsed = fieldsSchema.safeParse({
      kind: formData.get("kind"),
      inputMethod: formData.get("inputMethod"),
      text: (formData.get("text") as string) || undefined,
      question: (formData.get("question") as string) || undefined,
    });
    if (!parsed.success) {
      return NextResponse.json({ error: "Invalid request." }, { status: 400 });
    }
    const { kind, inputMethod, text, question } = parsed.data;

    let fullText = "";
    let titleLabel = "";

    if (inputMethod === "Upload Files") {
      const files: File[] = [];
      formData.getAll("files").forEach((f) => {
        if (f instanceof File) files.push(f);
      });
      const preExtractedTexts = formData.getAll("preExtractedText") as string[];
      const fileNames = formData.getAll("fileName") as string[];

      if (files.length === 0 && preExtractedTexts.length === 0) {
        return NextResponse.json(
          { error: "Please upload at least one file." },
          { status: 400 }
        );
      }

      const texts = preExtractedTexts.map((t) => t.trim()).filter(Boolean);
      const names = fileNames.map((n) => n.replace(/\.[^/.]+$/, ""));
      if (names.length === 0) {
        names.push(...files.map((f) => f.name.replace(/\.[^/.]+$/, "")));
      }
      titleLabel = names.join(", ");

      const tmpDir = path.join(process.cwd(), "tmp", "uploads");
      await mkdir(tmpDir, { recursive: true });
      for (const file of files) {
        const tmpPath = path.join(tmpDir, `${randomUUID()}-${path.basename(file.name)}`);
        await writeFile(tmpPath, Buffer.from(await file.arrayBuffer()));
        try {
          const extracted = await extractTextFromFile(tmpPath, apiKey);
          if (extracted.trim()) texts.push(extracted);
        } finally {
          await unlink(tmpPath).catch(() => {});
        }
      }
      fullText = texts.join("\n\n");
    } else {
      if (!text?.trim()) {
        return NextResponse.json(
          { error: kind === "response" ? "Please enter a question." : "Please enter a topic." },
          { status: 400 }
        );
      }
      fullText = text;
      titleLabel = text.trim().slice(0, 80) + (text.trim().length > 80 ? "…" : "");
    }

    if (!fullText.trim()) {
      return NextResponse.json({ error: "No text content to process." }, { status: 400 });
    }

    const sourceText = kind === "discussion" ? extractPartAText(fullText) : fullText;
    const result = await generateWizardPrompts(kind, sourceText, question, apiKey);

    return NextResponse.json({
      ...result,
      extractedText: fullText,
      titleLabel,
    });
  } catch (error: unknown) {
    const message = error instanceof Error ? error.message : "An error occurred.";
    console.error("Wizard prompts error:", error);
    return NextResponse.json({ error: message }, { status: 500 });
  }
}
