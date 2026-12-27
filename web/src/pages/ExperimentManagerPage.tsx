import { useMemo } from "react";
import { useQuery } from "@tanstack/react-query";
import {
  createColumnHelper,
  flexRender,
  getCoreRowModel,
  useReactTable,
} from "@tanstack/react-table";
import { apiRequest, type ExperimentRecord } from "../api/client";
import { useAuth } from "../context/AuthContext";

const col = createColumnHelper<ExperimentRecord>();

export function ExperimentManagerPage() {
  const { token, isAuthenticated } = useAuth();
  const q = useQuery({
    queryKey: ["experiments", token],
    queryFn: () =>
      apiRequest<{ experiments: ExperimentRecord[] }>("/api/v1/experiments", token),
    enabled: isAuthenticated,
  });

  const columns = useMemo(
    () => [
      col.accessor("id", { header: "ID" }),
      col.accessor("name", { header: "Name" }),
      col.accessor("dataset_id", { header: "Dataset" }),
      col.accessor("status", { header: "Status" }),
      col.accessor((row) => row.hyperparams.optimizer, {
        id: "optimizer",
        header: "Optimizer",
      }),
      col.accessor((row) => row.hyperparams.epochs, {
        id: "epochs",
        header: "Epochs",
      }),
    ],
    [],
  );

  const table = useReactTable({
    data: q.data?.experiments ?? [],
    columns,
    getCoreRowModel: getCoreRowModel(),
  });

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-xl font-semibold">Experiment Manager</h1>
        <p className="text-sm text-muted">
          Persistent SQLite experiment registry and hyperparameter tracking.
        </p>
      </div>
      <div className="lab-card overflow-x-auto">
        {!isAuthenticated ? (
          <p className="text-sm text-muted">Authenticate in Settings to view experiments.</p>
        ) : (
          <table className="w-full text-left text-sm">
            <thead className="border-b border-border text-xs text-muted">
              {table.getHeaderGroups().map((hg) => (
                <tr key={hg.id}>
                  {hg.headers.map((h) => (
                    <th key={h.id} className="py-2 pr-4">
                      {flexRender(h.column.columnDef.header, h.getContext())}
                    </th>
                  ))}
                </tr>
              ))}
            </thead>
            <tbody className="divide-y divide-border font-mono text-xs">
              {table.getRowModel().rows.map((row) => (
                <tr key={row.id}>
                  {row.getVisibleCells().map((cell) => (
                    <td key={cell.id} className="py-2.5 pr-4">
                      {flexRender(cell.column.columnDef.cell, cell.getContext())}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
