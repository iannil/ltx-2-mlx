import React from "react";
import { CheckCircle2, Clock, Loader2, RotateCcw, Square, Trash2, X, XCircle } from "lucide-react";
import { useStudio } from "../store/studio";
import type { JobStatus } from "../types";

function StatusBadge({ status }: { status: JobStatus }) {
  const map: Record<JobStatus, { label: string; color: string; icon: React.ReactNode }> = {
    queued: { label: "排队中", color: "#8e8e93", icon: <Clock className="w-3 h-3" /> },
    running: { label: "运行中", color: "#0071e3", icon: <Loader2 className="w-3 h-3 animate-spin" /> },
    completed: { label: "已完成", color: "#34c759", icon: <CheckCircle2 className="w-3 h-3" /> },
    failed: { label: "失败", color: "#ff3b30", icon: <XCircle className="w-3 h-3" /> },
    cancelled: { label: "已取消", color: "#ff9500", icon: <Square className="w-3 h-3" /> },
    interrupted: { label: "已中断", color: "#ff9500", icon: <XCircle className="w-3 h-3" /> },
  };
  const info = map[status];
  return (
    <span className="inline-flex items-center gap-1 text-[11px] font-medium" style={{ color: info.color }}>
      {info.icon}
      {info.label}
    </span>
  );
}

export const JobDrawer: React.FC = () => {
  const { drawerOpen, setDrawerOpen, jobs, activeJobId, setActiveJobId, cancelJob, deleteJob, recallFromJob } =
    useStudio();

  if (!drawerOpen) return null;

  return (
    <div className="fixed inset-0 z-50 flex justify-end">
      <div className="fixed inset-0 bg-black/25 backdrop-blur-[2px]" onClick={() => setDrawerOpen(false)} />
      <div
        className="relative w-full max-w-[420px] h-full flex flex-col"
        style={{
          background: "var(--bg-surface)",
          borderLeft: "1px solid var(--border-hairline)",
          boxShadow: "var(--shadow-elevated)",
        }}
      >
        <div
          className="px-5 py-4 flex items-center justify-between"
          style={{ borderBottom: "1px solid var(--border-hairline)" }}
        >
          <div>
            <h2 className="text-[15px] font-semibold">任务队列与历史</h2>
            <p className="text-[12px]" style={{ color: "var(--text-secondary)" }}>
              串行执行保护统一内存，支持随时终止
            </p>
          </div>
          <button type="button" onClick={() => setDrawerOpen(false)} className="apple-btn-secondary !p-1.5">
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-4 space-y-2.5">
          {jobs.length === 0 ? (
            <div className="text-center py-12 text-[13px]" style={{ color: "var(--text-secondary)" }}>
              暂无任务记录
            </div>
          ) : (
            jobs.map((job) => {
              const selected = job.id === activeJobId;
              return (
                <div
                  key={job.id}
                  onClick={() => {
                    setActiveJobId(job.id);
                    setDrawerOpen(false);
                  }}
                  className="p-3 rounded-[12px] cursor-pointer transition-colors"
                  style={{
                    background: selected ? "var(--accent-soft)" : "var(--bg-subtle)",
                    border: `1px solid ${selected ? "var(--accent)" : "var(--border-hairline)"}`,
                  }}
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <div className="text-[13px] font-medium truncate">{job.label}</div>
                      <div className="flex items-center gap-2 mt-1">
                        <StatusBadge status={job.status} />
                        <span className="text-[11px] font-mono-num" style={{ color: "var(--text-tertiary)" }}>
                          {job.kind}
                        </span>
                      </div>
                    </div>
                    <div className="flex items-center gap-1 shrink-0" onClick={(e) => e.stopPropagation()}>
                      {(job.status === "running" || job.status === "queued") && (
                        <button
                          type="button"
                          onClick={() => cancelJob(job.id)}
                          title="取消任务"
                          className="apple-btn-secondary !p-1.5 !text-[#ff3b30]"
                        >
                          <Square className="w-3.5 h-3.5" />
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={() => {
                          recallFromJob(job);
                          setDrawerOpen(false);
                        }}
                        title="复用参数"
                        className="apple-btn-secondary !p-1.5"
                      >
                        <RotateCcw className="w-3.5 h-3.5" />
                      </button>
                      {job.status !== "running" && (
                        <button
                          type="button"
                          onClick={() => deleteJob(job.id, false)}
                          title="删除记录"
                          className="apple-btn-secondary !p-1.5"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      )}
                    </div>
                  </div>
                  {job.status === "running" && (
                    <div className="mt-2.5">
                      <div className="h-1.5 rounded-full overflow-hidden" style={{ background: "var(--bg-surface)" }}>
                        <div
                          className="h-full rounded-full transition-all"
                          style={{ width: `${Math.max(4, job.progress.percent)}%`, background: "var(--accent)" }}
                        />
                      </div>
                      <div className="text-[11px] font-mono-num mt-1 truncate" style={{ color: "var(--text-secondary)" }}>
                        {job.progress.stage} · {Math.round(job.progress.percent)}%
                      </div>
                    </div>
                  )}
                </div>
              );
            })
          )}
        </div>
      </div>
    </div>
  );
};
