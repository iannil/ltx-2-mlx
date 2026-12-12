import React, { useState } from "react";
import { Download, Film, RotateCcw, Trash2 } from "lucide-react";
import { api } from "../api/client";
import { useStudio } from "../store/studio";

export const LibraryWorkspace: React.FC = () => {
  const { jobs, recallFromJob, deleteJob, setActiveJobId } = useStudio();
  const [filterKind, setFilterKind] = useState<string>("all");

  const completed = jobs.filter((j) => {
    if (j.status !== "completed" || !j.output_path) return false;
    if (filterKind !== "all" && j.kind !== filterKind) return false;
    return true;
  });

  const kinds = Array.from(new Set(jobs.filter((j) => j.status === "completed").map((j) => j.kind)));

  return (
    <div className="space-y-5">
      <div className="flex items-center justify-between flex-wrap gap-3">
        <div>
          <h1 className="text-[20px] font-semibold tracking-tight m-0">作品画廊</h1>
          <p className="text-[12.5px] mt-0.5 m-0" style={{ color: "var(--text-secondary)" }}>
            浏览历史生成的视频与输出产物，支持一键将参数回填至对应工作区
          </p>
        </div>

        <div className="apple-segmented">
          <button
            type="button"
            onClick={() => setFilterKind("all")}
            className={`apple-segmented-item ${filterKind === "all" ? "active" : ""}`}
          >
            全部 ({jobs.filter((j) => j.status === "completed" && j.output_path).length})
          </button>
          {kinds.map((k) => (
            <button
              key={k}
              type="button"
              onClick={() => setFilterKind(k)}
              className={`apple-segmented-item ${filterKind === k ? "active" : ""}`}
            >
              {k}
            </button>
          ))}
        </div>
      </div>

      {completed.length === 0 ? (
        <div className="apple-card p-12 text-center">
          <Film className="w-8 h-8 mx-auto mb-2.5" style={{ color: "var(--text-tertiary)" }} />
          <div className="text-[14px] font-semibold">暂无已完成的作品</div>
          <p className="text-[12.5px] mt-1" style={{ color: "var(--text-secondary)" }}>
            前往「创作生成」或「音视频编辑」运行任务后，结果会自动归档在这里。
          </p>
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
          {completed.map((job) => {
            const isVideo = job.output_path && /\.(mp4|mov|webm|mkv)$/i.test(job.output_path);
            return (
              <div key={job.id} className="apple-card overflow-hidden flex flex-col">
                {isVideo && job.output_path ? (
                  <div className="bg-black aspect-video">
                    <video
                      src={api.mediaUrl(job.output_path)}
                      controls
                      preload="metadata"
                      className="w-full h-full object-contain"
                    />
                  </div>
                ) : (
                  <div
                    className="aspect-video flex items-center justify-center text-[12px] font-mono-num p-4 text-center"
                    style={{ background: "var(--bg-subtle)", color: "var(--text-secondary)" }}
                  >
                    {job.output_path}
                  </div>
                )}

                <div className="p-3.5 flex-1 flex flex-col justify-between gap-3">
                  <div>
                    <div className="flex items-center justify-between gap-2">
                      <span
                        className="text-[11px] font-mono-num px-2 py-0.5 rounded-full"
                        style={{ background: "var(--accent-soft)", color: "var(--accent)" }}
                      >
                        {job.kind}
                      </span>
                      <span className="text-[11px] font-mono-num" style={{ color: "var(--text-tertiary)" }}>
                        {new Date(job.created_at).toLocaleString()}
                      </span>
                    </div>
                    <div
                      onClick={() => setActiveJobId(job.id)}
                      className="text-[13px] font-medium mt-2 line-clamp-2 cursor-pointer"
                    >
                      {job.label}
                    </div>
                  </div>

                  <div className="flex items-center justify-between gap-2 pt-2" style={{ borderTop: "1px solid var(--border-hairline)" }}>
                    <button
                      type="button"
                      onClick={() => recallFromJob(job)}
                      className="apple-btn-secondary !py-1.5 !px-2.5 !text-[12px]"
                    >
                      <RotateCcw className="w-3.5 h-3.5" />
                      <span>复用参数</span>
                    </button>
                    <div className="flex items-center gap-1.5">
                      {job.output_path && isVideo && (
                        <a
                          href={api.mediaUrl(job.output_path)}
                          download
                          className="apple-btn-secondary !p-1.5 no-underline"
                          title="下载"
                        >
                          <Download className="w-3.5 h-3.5" />
                        </a>
                      )}
                      <button
                        type="button"
                        onClick={() => deleteJob(job.id, false)}
                        className="apple-btn-secondary !p-1.5"
                        title="移除记录"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};
