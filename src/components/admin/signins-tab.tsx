"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Card, CardContent } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Pagination } from "@/components/admin-pagination";
import { SortableTh, formatDateHK } from "@/components/admin/table-ui";

interface SignInRow {
  id: string;
  userName: string | null;
  email: string | null;
  provider: string;
  createdAt: string;
}

type SignInSortKey = "userName" | "createdAt";

export function SignInsTab() {
  const [rows, setRows] = useState<SignInRow[]>([]);
  const [sortBy, setSortBy] = useState<SignInSortKey>("createdAt");
  const [sortDesc, setSortDesc] = useState(true);
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(20);

  const load = useCallback(async () => {
    const params = new URLSearchParams({
      sortBy,
      sortOrder: sortDesc ? "desc" : "asc",
    });
    try {
      const res = await fetch(`/api/admin/sign-ins?${params}`);
      if (res.ok) {
        const data = await res.json();
        setRows(data.signIns || []);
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
      const k = key as SignInSortKey;
      if (sortBy === k) setSortDesc((prev) => !prev);
      else {
        setSortBy(k);
        setSortDesc(false);
      }
      setPage(1);
    },
    [sortBy]
  );

  return rows.length === 0 ? (
    <Card>
      <CardContent className="py-8 text-center">
        <p className="text-muted-foreground">No sign-in records found.</p>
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
                label="Date &amp; Time"
                sortKey="createdAt"
                activeSortKey={sortBy}
                isDesc={sortDesc}
                onSort={toggleSort}
              />
              <th className="p-3 text-left font-medium">Provider</th>
            </tr>
          </thead>
          <tbody>
            {rows
              .slice(
                (Math.min(page, Math.max(1, Math.ceil(rows.length / pageSize))) - 1) * pageSize,
                Math.min(page, Math.max(1, Math.ceil(rows.length / pageSize))) * pageSize
              )
              .map((s) => (
                <tr
                  key={s.id}
                  className="border-b last:border-0 hover:bg-muted/30 transition-colors"
                >
                  <td className="p-3">
                    <div className="font-medium">
                      {s.userName || "Unknown"}
                    </div>
                    <div className="text-xs text-muted-foreground">
                      {s.email}
                    </div>
                  </td>
                  <td className="p-3 whitespace-nowrap">
                    {formatDateHK(s.createdAt)}
                  </td>
                  <td className="p-3">
                    <Badge variant="secondary">{s.provider}</Badge>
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
