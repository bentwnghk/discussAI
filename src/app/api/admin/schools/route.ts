import { NextResponse } from "next/server";
import { z } from "zod";
import { guard } from "@/lib/api-staff";
import {
  createSchool,
  findDomainClash,
  listSchools,
  normalizeDomains,
} from "@/lib/db/schools";

const createSchema = z.object({
  name: z.string().min(1).max(200),
  domains: z.array(z.string().max(253)).max(20).default([]),
  monthlyCredits: z.number().min(0).max(100000),
});

/** Every school, with user and class counts. Super-admin only. */
export async function GET() {
  const gate = await guard("super-admin");
  if (gate.response) return gate.response;

  try {
    return NextResponse.json({ schools: await listSchools() });
  } catch (error) {
    console.error("Admin schools GET error:", error);
    return NextResponse.json({ error: "Failed to fetch schools." }, { status: 500 });
  }
}

export async function POST(req: Request) {
  const gate = await guard("super-admin");
  if (gate.response) return gate.response;

  try {
    const parsed = createSchema.safeParse(await req.json());
    if (!parsed.success) {
      return NextResponse.json({ error: "Invalid request body." }, { status: 400 });
    }

    const { domains, invalid } = normalizeDomains(parsed.data.domains);
    if (invalid.length > 0) {
      return NextResponse.json(
        { error: `These do not look like email domains: ${invalid.join(", ")}` },
        { status: 400 }
      );
    }
    const clash = await findDomainClash(domains);
    if (clash) {
      return NextResponse.json(
        { error: `A domain is already listed by ${clash}.` },
        { status: 400 }
      );
    }

    const id = await createSchool({
      name: parsed.data.name.trim(),
      domains,
      monthlyCredits: parsed.data.monthlyCredits,
    });
    return NextResponse.json({ id });
  } catch (error) {
    console.error("Admin schools POST error:", error);
    return NextResponse.json({ error: "Failed to create the school." }, { status: 500 });
  }
}
