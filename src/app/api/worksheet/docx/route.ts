import { NextRequest, NextResponse } from "next/server";
import { z } from "zod";
import { and, eq } from "drizzle-orm";
import { auth } from "@/lib/auth";
import { db } from "@/lib/db";
import { discussionSessions } from "@/lib/db/schema";
import { generateWorksheetDocx } from "@/lib/export/worksheet-docx";
import { answersCodeFor } from "@/lib/answers-code";
import { audioFileAvailable } from "@/lib/audio-file";
import { resolveVersion, resolveWorksheet } from "@/lib/worksheet/version";
import type { AdjustedVersions } from "@/types";

const requestSchema = z.object({
  sessionId: z.uuid(),
  level: z.enum(["original", "simpler", "advanced"]),
  exercises: z.array(z.enum(["blanks", "scramble", "matching"])).min(1),
  copy: z.enum(["student", "teacher"]),
  answersCode: z.string().trim().max(8).optional(),
});

export async function POST(req: NextRequest) {
  try {
    const session = await auth();
    if (!session?.user?.id) {
      return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
    }

    const parsed = requestSchema.safeParse(await req.json().catch(() => null));
    if (!parsed.success) {
      return NextResponse.json({ error: "Choose at least one exercise." }, { status: 400 });
    }
    const { sessionId, level, exercises, copy } = parsed.data;

    const [saved] = await db
      .select()
      .from(discussionSessions)
      .where(
        and(eq(discussionSessions.id, sessionId), eq(discussionSessions.userId, session.user.id))
      );
    if (!saved) {
      return NextResponse.json({ error: "Session not found." }, { status: 404 });
    }

    const version = resolveVersion(saved, level);
    const worksheet = resolveWorksheet(saved, level);
    if (!version || !worksheet) {
      return NextResponse.json({ error: "Generate the worksheet first." }, { status: 404 });
    }

    if (exercises.includes("blanks")) {
      const audioUrl =
        level === "original"
          ? saved.audioUrl
          : ((saved.adjustedVersions as AdjustedVersions | null)?.[level]?.audioUrl ?? null);
      if (!(await audioFileAvailable(audioUrl))) {
        return NextResponse.json(
          { error: "This version has no audio left, so Fill in the blanks cannot be included." },
          { status: 409 }
        );
      }
    }

    // A kept copy's teacher copy needs the code its source's owner hands out.
    if (copy === "teacher" && saved.sourceSessionId) {
      const expected = answersCodeFor(saved.sourceSessionId);
      if ((parsed.data.answersCode ?? "").toUpperCase() !== expected) {
        return NextResponse.json(
          { error: "That answers code is not right. Ask the teacher who shared this session." },
          { status: 403 }
        );
      }
    }

    const host = req.headers.get("host");
    const proto = req.headers.get("x-forwarded-proto") || "https";
    const origin = host ? `${proto}://${host}` : process.env.NEXTAUTH_URL || "";

    const buffer = await generateWorksheetDocx({
      title: saved.title,
      level,
      sessionType: saved.sessionType,
      items: version.items,
      worksheet,
      exercises,
      answers: copy === "teacher",
      accessCode: saved.accessCode,
      appOrigin: origin,
    });

    return new NextResponse(new Uint8Array(buffer), {
      headers: {
        "Content-Type":
          "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "Content-Disposition": `attachment; filename="worksheet.docx"`,
        "Content-Length": buffer.length.toString(),
      },
    });
  } catch (error) {
    console.error("Worksheet DOCX error:", error);
    return NextResponse.json({ error: "Failed to generate document." }, { status: 500 });
  }
}
