import { NextResponse } from "next/server";
import { auth } from "@/lib/auth";
import { getUserMonthlyLedger, getUserPurchases } from "@/lib/db/credits";

export async function GET() {
  try {
    const session = await auth();
    if (!session?.user?.id) {
      return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
    }

    const purchasesList = await getUserPurchases(session.user.id);
    const monthlyLedger = await getUserMonthlyLedger(session.user.id);
    return NextResponse.json({ purchases: purchasesList, monthlyLedger });
  } catch (error) {
    console.error("Get purchases error:", error);
    return NextResponse.json({ error: "Failed to get purchases" }, { status: 500 });
  }
}
