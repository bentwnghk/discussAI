"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Card, CardContent } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Pagination } from "@/components/admin-pagination";
import { SortableTh, formatDateHK } from "@/components/admin/table-ui";
import { formatCredits } from "@/lib/utils";

interface PurchaseRow {
  id: string;
  userName: string | null;
  email: string | null;
  planName: string;
  creditsAmount: number;
  amountHKD: number;
  status: string;
  createdAt: string;
}

interface MonthlyLedgerRow {
  id: string;
  userName: string | null;
  email: string | null;
  type: "monthly_grant" | "monthly_reset";
  /** Credits granted (positive) or discarded at the monthly reset (negative). */
  amount: number;
  monthlyPeriod: string | null;
  description: string | null;
  createdAt: string;
}

/** One row of the Purchases table: a Stripe purchase or a monthly credit ledger entry. */
interface AdminPurchaseRow {
  id: string;
  userName: string | null;
  email: string | null;
  /** Package name, or the ledger description for monthly credit rows. */
  label: string;
  credits: number;
  amountHKD: number | null;
  status: string;
  createdAt: string;
  kind: "purchase" | "monthly";
}

type PurchaseSortKey = "userName" | "createdAt" | "planName" | "amountHKD";

export function PurchasesTab() {
  const [purchases, setPurchases] = useState<PurchaseRow[]>([]);
  const [monthlyLedger, setMonthlyLedger] = useState<MonthlyLedgerRow[]>([]);
  const [sortBy, setSortBy] = useState<PurchaseSortKey>("createdAt");
  const [sortDesc, setSortDesc] = useState(true);
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(20);

  const load = useCallback(async () => {
    const params = new URLSearchParams({
      sortBy,
      sortOrder: sortDesc ? "desc" : "asc",
    });
    try {
      const res = await fetch(`/api/admin/purchases?${params}`);
      if (res.ok) {
        const data = await res.json();
        setPurchases(data.purchases || []);
        setMonthlyLedger(data.monthlyLedger || []);
      }
    } catch {}
  }, [sortBy, sortDesc]);

  const initialLoad = useRef(true);
  useEffect(() => {
    if (initialLoad.current) {
      initialLoad.current = false;
      load();
    } else {
      load();
    }
  }, [load]);

  const toggleSort = useCallback(
    (key: string) => {
      const k = key as PurchaseSortKey;
      if (sortBy === k) setSortDesc((prev) => !prev);
      else {
        setSortBy(k);
        setSortDesc(false);
      }
      setPage(1);
    },
    [sortBy]
  );

  // Purchases and monthly credit ledger entries, merged and sorted by the
  // selected key (the server sorts each list; the merge happens client-side).
  const rows = useMemo(() => {
    const merged: AdminPurchaseRow[] = [
      ...purchases.map((p) => ({
        id: p.id,
        userName: p.userName,
        email: p.email,
        label: p.planName,
        credits: p.creditsAmount,
        amountHKD: p.amountHKD,
        status: p.status,
        createdAt: p.createdAt,
        kind: "purchase" as const,
      })),
      ...monthlyLedger.map((m) => ({
        id: m.id,
        userName: m.userName,
        email: m.email,
        label:
          m.description ||
          (m.type === "monthly_grant" ? "Monthly credits" : "Monthly credits expired"),
        credits: m.amount,
        amountHKD: null,
        status: m.type === "monthly_grant" ? "granted" : "expired",
        createdAt: m.createdAt,
        kind: "monthly" as const,
      })),
    ];
    const dir = sortDesc ? -1 : 1;
    const compare = (a: AdminPurchaseRow, b: AdminPurchaseRow) => {
      switch (sortBy) {
        case "userName":
          return (a.userName ?? "").localeCompare(b.userName ?? "");
        case "planName":
          return a.label.localeCompare(b.label);
        case "amountHKD":
          // Monthly credit rows carry no payment; they sort as 0.
          return (a.amountHKD ?? 0) - (b.amountHKD ?? 0);
        default:
          return (
            new Date(a.createdAt).getTime() - new Date(b.createdAt).getTime()
          );
      }
    };
    return merged.sort((a, b) => dir * compare(a, b));
  }, [purchases, monthlyLedger, sortBy, sortDesc]);

  return rows.length === 0 ? (
    <Card>
      <CardContent className="py-8 text-center">
        <p className="text-muted-foreground">No purchases or monthly credits found.</p>
      </CardContent>
    </Card>
  ) : (
    <>
      <div className="rounded-md border overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="border-b bg-muted/50">
              <SortableTh
                label="User"
                sortKey="userName"
                activeSortKey={sortBy}
                isDesc={sortDesc}
                onSort={toggleSort}
              />
              <SortableTh
                label="Date"
                sortKey="createdAt"
                activeSortKey={sortBy}
                isDesc={sortDesc}
                onSort={toggleSort}
              />
              <SortableTh
                label="Package"
                sortKey="planName"
                activeSortKey={sortBy}
                isDesc={sortDesc}
                onSort={toggleSort}
              />
              <SortableTh
                label="Amount Paid"
                sortKey="amountHKD"
                activeSortKey={sortBy}
                isDesc={sortDesc}
                onSort={toggleSort}
              />
              <th className="p-3 text-left font-medium">Credits</th>
              <th className="p-3 text-left font-medium">Status</th>
            </tr>
          </thead>
          <tbody>
            {rows
              .slice(
                (Math.min(page, Math.max(1, Math.ceil(rows.length / pageSize))) - 1) * pageSize,
                Math.min(page, Math.max(1, Math.ceil(rows.length / pageSize))) * pageSize
              )
              .map((row) => (
                <tr
                  key={row.id}
                  className="border-b last:border-0 hover:bg-muted/30 transition-colors"
                >
                  <td className="p-3">
                    <div className="font-medium">
                      {row.userName || "Unknown"}
                    </div>
                    <div className="text-xs text-muted-foreground">
                      {row.email}
                    </div>
                  </td>
                  <td className="p-3 whitespace-nowrap">
                    {formatDateHK(row.createdAt)}
                  </td>
                  <td className="p-3">{row.label}</td>
                  <td className="p-3 whitespace-nowrap font-medium">
                    {row.amountHKD !== null
                      ? `HK$${row.amountHKD.toFixed(2)}`
                      : "—"}
                  </td>
                  <td
                    className={`p-3 ${
                      row.kind === "monthly"
                        ? row.credits < 0
                          ? "text-red-600 dark:text-red-400"
                          : "text-green-600 dark:text-green-400"
                        : ""
                    }`}
                  >
                    {row.kind === "monthly" && row.credits > 0
                      ? `+${formatCredits(row.credits)}`
                      : formatCredits(row.credits)}
                  </td>
                  <td className="p-3">
                    <Badge
                      variant={
                        row.kind === "monthly"
                          ? row.status === "granted"
                            ? "secondary"
                            : "outline"
                          : row.status === "completed"
                            ? "default"
                            : row.status === "pending"
                              ? "secondary"
                              : "destructive"
                      }
                    >
                      {row.status}
                    </Badge>
                  </td>
                </tr>
              ))}
          </tbody>
        </table>
      </div>
      <Pagination
        total={rows.length}
        pageSize={pageSize}
        currentPage={page}
        onPageChange={setPage}
        onPageSizeChange={(size) => {
          setPageSize(size);
          setPage(1);
        }}
      />
    </>
  );
}
