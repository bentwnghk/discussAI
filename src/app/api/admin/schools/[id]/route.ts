import { NextResponse } from "next/server";
import { z } from "zod";
import { guard } from "@/lib/api-staff";
import {
  deleteSchool,
  findDomainClash,
  normalizeDomains,
  updateSchool,
} from "@/lib/db/schools";
import { applySchoolGrantChange } from "@/lib/db/credits";

const patchSchema = z.object({
  name: z.string().min(1).max(200).optional(),
  domains: z.array(z.string().max(253)).max(20).optional(),
  monthlyCredits: z.number().min(0).max(100000).optional(),
});

/** Renames a school, changes its domains, or changes its monthly credit grant. */
export async function PATCH(
  req: Request,
  { params }: { params: Promise<{ id: string }> }
) {
  const gate = await guard("super-admin");
  if (gate.response) return gate.response;

  try {
    const { id } = await params;
    const parsed = patchSchema.safeParse(await req.json());
    if (!parsed.success) {
      return NextResponse.json({ error: "Invalid request body." }, { status: 400 });
    }

    let domains: string[] | undefined;
    if (parsed.data.domains !== undefined) {
      const normalized = normalizeDomains(parsed.data.domains);
      if (normalized.invalid.length > 0) {
        return NextResponse.json(
          { error: `These do not look like email domains: ${normalized.invalid.join(", ")}` },
          { status: 400 }
        );
      }
      const clash = await findDomainClash(normalized.domains, id);
      if (clash) {
        return NextResponse.json(
          { error: `A domain is already listed by ${clash}.` },
          { status: 400 }
        );
      }
      domains = normalized.domains;
    }

    const ok = await updateSchool(id, {
      name: parsed.data.name?.trim(),
      domains,
      monthlyCredits: parsed.data.monthlyCredits,
    });
    if (!ok) {
      return NextResponse.json({ error: "School not found." }, { status: 404 });
    }

    // A raise reaches members at once; a lowering waits for the 1st.
    if (parsed.data.monthlyCredits !== undefined) {
      await applySchoolGrantChange(id);
    }
    return NextResponse.json({ ok: true });
  } catch (error) {
    console.error("Admin school PATCH error:", error);
    return NextResponse.json({ error: "Failed to update the school." }, { status: 500 });
  }
}

/** Deletes a school. Its classes and memberships go; its users stay. */
export async function DELETE(
  _req: Request,
  { params }: { params: Promise<{ id: string }> }
) {
  const gate = await guard("super-admin");
  if (gate.response) return gate.response;

  try {
    const { id } = await params;
    const ok = await deleteSchool(id);
    if (!ok) {
      return NextResponse.json({ error: "School not found." }, { status: 404 });
    }
    return NextResponse.json({ ok: true });
  } catch (error) {
    console.error("Admin school DELETE error:", error);
    return NextResponse.json({ error: "Failed to delete the school." }, { status: 500 });
  }
}
