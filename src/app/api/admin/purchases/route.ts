import { NextRequest, NextResponse } from "next/server";
import { guard } from "@/lib/api-staff";
import { db } from "@/lib/db";
import { purchases, users, creditTransactions } from "@/lib/db/schema";
import { desc, asc, sql, inArray } from "drizzle-orm";

export async function GET(req: NextRequest) {
  const gate = await guard("super-admin");
  if (gate.response) return gate.response;

  try {
    const { searchParams } = new URL(req.url);
    const sortBy = searchParams.get("sortBy") || "createdAt";
    const sortOrder = searchParams.get("sortOrder") || "desc";

    const orderColumn =
      sortBy === "userName"
        ? users.name
        : sortBy === "planName"
          ? purchases.planName
          : sortBy === "amountHKD"
            ? purchases.amountHKD
            : purchases.createdAt;

    const orderFn = sortOrder === "asc" ? asc : desc;

    const rows = await db
      .select({
        id: purchases.id,
        userName: users.name,
        email: users.email,
        planName: purchases.planName,
        creditsAmount: purchases.creditsAmount,
        amountHKD: purchases.amountHKD,
        status: purchases.status,
        createdAt: purchases.createdAt,
      })
      .from(purchases)
      .innerJoin(users, sql`${purchases.userId} = ${users.id}`)
      .orderBy(orderFn(orderColumn));

    const monthlyLedger = await db
      .select({
        id: creditTransactions.id,
        userName: users.name,
        email: users.email,
        type: creditTransactions.type,
        amount: creditTransactions.amount,
        monthlyPeriod: creditTransactions.monthlyPeriod,
        description: creditTransactions.description,
        createdAt: creditTransactions.createdAt,
      })
      .from(creditTransactions)
      .innerJoin(users, sql`${creditTransactions.userId} = ${users.id}`)
      .where(inArray(creditTransactions.type, ["monthly_grant", "monthly_reset"]))
      .orderBy(desc(creditTransactions.createdAt));

    return NextResponse.json({ purchases: rows, monthlyLedger });
  } catch (error) {
    console.error("Admin purchases GET error:", error);
    return NextResponse.json(
      { error: "Failed to fetch purchases." },
      { status: 500 }
    );
  }
}
