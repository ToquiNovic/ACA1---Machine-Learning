interface TooltipEntry {
  name?: string;
  value?: number | string;
  color?: string;
}

interface ChartTooltipProps {
  active?: boolean;
  payload?: TooltipEntry[];
  label?: string | number;
  valueSuffix?: string;
}

export function ChartTooltip({
  active,
  payload,
  label,
  valueSuffix = "",
}: ChartTooltipProps) {
  if (!active || !payload || payload.length === 0) {
    return null;
  }

  return (
    <div className="rounded-xl border border-slate-200 bg-white/95 px-3 py-2 text-xs shadow-xl backdrop-blur-md dark:border-slate-700 dark:bg-slate-900/95">
      {label !== undefined && label !== "" ? (
        <p className="mb-1.5 border-b border-slate-200 pb-1 font-semibold text-slate-900 dark:border-slate-700/80 dark:text-slate-100">
          {label}
        </p>
      ) : null}
      <div className="flex flex-col gap-1">
        {payload.map((entry, idx) => (
          <div key={`${entry.name ?? "val"}-${idx}`} className="flex items-center justify-between gap-4">
            <span className="flex items-center gap-1.5 text-slate-600 dark:text-slate-300">
              <span
                className="h-2.5 w-2.5 shrink-0 rounded-full"
                style={{ backgroundColor: entry.color ?? "#10b981" }}
              />
              {entry.name}
            </span>
            <span className="font-mono font-bold text-slate-900 dark:text-white">
              {entry.value}
              {valueSuffix}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}
