import { NextRequest, NextResponse } from "next/server";
import { z } from "zod";
import { auth } from "@/lib/auth";
import { getUserApiKey } from "@/lib/db/user-api-key";
import { extractHandwrittenNotes } from "@/lib/file-processing/image-ocr";

export const maxDuration = 60;

const MAX_IMAGE_BYTES = 6 * 1024 * 1024;
const ALLOWED_TYPES = ["image/jpeg", "image/png", "image/webp"];

const fieldsSchema = z.object({
  context: z.string().max(5000).optional(),
});

export async function POST(req: NextRequest) {
  try {
    const session = await auth();
    if (!session?.user?.id) {
      return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
    }

    const formData = await req.formData();
    const fields = fieldsSchema.safeParse({
      context: (formData.get("context") as string) || undefined,
    });
    const image = formData.get("image");
    if (!fields.success || !(image instanceof File)) {
      return NextResponse.json({ error: "Please add a photo." }, { status: 400 });
    }
    if (!ALLOWED_TYPES.includes(image.type)) {
      return NextResponse.json(
        { error: "Please use a JPG, PNG or WebP photo." },
        { status: 400 }
      );
    }
    if (image.size > MAX_IMAGE_BYTES) {
      return NextResponse.json(
        { error: "That photo is too large. Try again with a smaller one." },
        { status: 413 }
      );
    }

    const apiKey = await getUserApiKey(session.user.id);
    const text = await extractHandwrittenNotes(
      { data: Buffer.from(await image.arrayBuffer()), mimeType: image.type },
      fields.data.context ?? "",
      apiKey
    );

    return NextResponse.json({ text });
  } catch (error: unknown) {
    console.error("Wizard OCR error:", error);
    return NextResponse.json(
      { error: "Sorry, we couldn't read that photo. Please try again." },
      { status: 500 }
    );
  }
}
