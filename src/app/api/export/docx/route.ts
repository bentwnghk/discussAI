import { NextRequest, NextResponse } from "next/server";
import { auth } from "@/lib/auth";
import { generateDocx } from "@/lib/export/docx-generator";
import { filenamePart } from "@/lib/utils";
import type { DialogueItem, LearningNotes } from "@/types";

export async function POST(req: NextRequest) {
  try {
    const session = await auth();
    if (!session?.user?.id) {
      return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
    }

    const body = await req.json();
    const { transcript, learningNotes, title, extractedText, accessCode, sessionType } = body as {
      transcript: DialogueItem[];
      learningNotes: LearningNotes;
      title?: string;
      extractedText?: string;
      accessCode?: string;
      sessionType?: string;
    };

    if (!transcript || !learningNotes) {
      return NextResponse.json(
        { error: "Transcript and learning notes are required." },
        { status: 400 }
      );
    }

    const host = req.headers.get("host");
    const proto = req.headers.get("x-forwarded-proto") || "https";
    const origin = host ? `${proto}://${host}` : process.env.NEXTAUTH_URL || "";

    const buffer = await generateDocx(transcript, learningNotes, title, extractedText, accessCode, origin, sessionType);

    const titlePart = filenamePart(title ?? "");
    const filename = titlePart
      ? `Mr.NG-DiscussAI-${titlePart}-notes.docx`
      : "Mr.NG-DiscussAI-notes.docx";

    return new NextResponse(new Uint8Array(buffer), {
      headers: {
        "Content-Type":
          "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "Content-Disposition": `attachment; filename="${filename}"`,
        "Content-Length": buffer.length.toString(),
      },
    });
  } catch (error) {
    console.error("DOCX export error:", error);
    return NextResponse.json(
      { error: "Failed to generate document." },
      { status: 500 }
    );
  }
}
