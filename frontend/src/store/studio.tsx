import React, { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api/client";
import type { JobRecord, ModelPackInfo, SystemInfo, WorkspaceId } from "../types";

export interface RecallPayload {
  kind: string;
  params: Record<string, unknown>;
  nonce: number;
}

interface StudioContextValue {
  theme: "light" | "dark";
  toggleTheme: () => void;
  workspace: WorkspaceId;
  setWorkspace: (ws: WorkspaceId) => void;
  systemInfo: SystemInfo | null;
  models: ModelPackInfo[];
  refreshModels: () => Promise<void>;
  activeModelPath: string;
  setActiveModelPath: (path: string) => void;
  activeModel: ModelPackInfo | null;
  jobs: JobRecord[];
  refreshJobs: () => Promise<void>;
  activeJobId: string | null;
  setActiveJobId: (id: string | null) => void;
  activeJob: JobRecord | null;
  activeJobLogs: string[];
  drawerOpen: boolean;
  setDrawerOpen: (open: boolean) => void;
  submitJob: (params: Record<string, unknown>, label?: string) => Promise<JobRecord>;
  cancelJob: (jobId: string) => Promise<void>;
  deleteJob: (jobId: string, deleteFiles?: boolean) => Promise<void>;
  recallPayload: RecallPayload | null;
  recallFromJob: (job: JobRecord) => void;
}

const StudioContext = createContext<StudioContextValue | null>(null);

function kindToWorkspace(kind: string): WorkspaceId {
  if (kind === "generate" || kind === "enhance") return "create";
  if (kind === "a2v" || kind === "retake" || kind === "extend" || kind === "lipdub") return "edit";
  if (kind === "ic_lora" || kind === "hdr_ic_lora" || kind === "demosaic" || kind === "add_mosaic") return "control";
  if (kind === "slice" || kind === "preprocess" || kind === "train") return "train";
  return "create";
}

export const StudioProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [theme, setTheme] = useState<"light" | "dark">(() => {
    const saved = localStorage.getItem("ltx-studio-theme");
    if (saved === "light" || saved === "dark") return saved;
    return window.matchMedia?.("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  });

  const [workspace, setWorkspace] = useState<WorkspaceId>("create");
  const [systemInfo, setSystemInfo] = useState<SystemInfo | null>(null);
  const [models, setModels] = useState<ModelPackInfo[]>([]);
  const [activeModelPath, setActiveModelPathState] = useState<string>(
    () => localStorage.getItem("ltx-studio-model") || ""
  );
  const [jobs, setJobs] = useState<JobRecord[]>([]);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [activeJobLogs, setActiveJobLogs] = useState<string[]>([]);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [recallPayload, setRecallPayload] = useState<RecallPayload | null>(null);
  const sseRef = useRef<EventSource | null>(null);

  useEffect(() => {
    const root = document.documentElement;
    if (theme === "dark") root.classList.add("dark");
    else root.classList.remove("dark");
    localStorage.setItem("ltx-studio-theme", theme);
  }, [theme]);

  const toggleTheme = useCallback(() => {
    setTheme((prev) => (prev === "dark" ? "light" : "dark"));
  }, []);

  const setActiveModelPath = useCallback((path: string) => {
    setActiveModelPathState(path);
    localStorage.setItem("ltx-studio-model", path);
  }, []);

  const refreshModels = useCallback(async () => {
    try {
      const res = await api.listModels();
      setModels(res.models);
      setActiveModelPathState((current) => {
        if (current && res.models.some((m) => m.path === current)) return current;
        if (res.models.length > 0) {
          const preferred = res.models.find((m) => m.version === "2.5") || res.models[0];
          localStorage.setItem("ltx-studio-model", preferred.path);
          return preferred.path;
        }
        return current;
      });
    } catch {
      // ignore initial offline error
    }
  }, []);

  const refreshJobs = useCallback(async () => {
    try {
      const res = await api.listJobs(150);
      setJobs(res.jobs);
    } catch {
      // ignore
    }
  }, []);

  useEffect(() => {
    api.getSystemInfo().then(setSystemInfo).catch(() => {});
    refreshModels();
    refreshJobs();
  }, [refreshModels, refreshJobs]);

  // Subscribe to SSE for active job
  useEffect(() => {
    if (sseRef.current) {
      sseRef.current.close();
      sseRef.current = null;
    }
    if (!activeJobId) {
      setActiveJobLogs([]);
      return;
    }

    let cancelled = false;
    api
      .getJob(activeJobId, 300)
      .then((res) => {
        if (cancelled) return;
        setActiveJobLogs(res.logs);
        setJobs((prev) => {
          const exists = prev.some((j) => j.id === res.job.id);
          return exists ? prev.map((j) => (j.id === res.job.id ? res.job : j)) : [res.job, ...prev];
        });
      })
      .catch(() => {});

    const es = new EventSource(`/api/jobs/${encodeURIComponent(activeJobId)}/events`);
    sseRef.current = es;

    es.addEventListener("status", (ev) => {
      try {
        const job = JSON.parse((ev as MessageEvent).data) as JobRecord;
        setJobs((prev) => {
          const exists = prev.some((j) => j.id === job.id);
          return exists ? prev.map((j) => (j.id === job.id ? job : j)) : [job, ...prev];
        });
      } catch {
        // ignore
      }
    });

    es.addEventListener("progress", (ev) => {
      try {
        const progress = JSON.parse((ev as MessageEvent).data);
        setJobs((prev) => prev.map((j) => (j.id === activeJobId ? { ...j, progress } : j)));
      } catch {
        // ignore
      }
    });

    es.addEventListener("preview", (ev) => {
      try {
        const data = JSON.parse((ev as MessageEvent).data) as { previews: string[] };
        setJobs((prev) =>
          prev.map((j) => (j.id === activeJobId ? { ...j, stepwise_previews: data.previews } : j))
        );
      } catch {
        // ignore
      }
    });

    es.addEventListener("log", (ev) => {
      try {
        const data = JSON.parse((ev as MessageEvent).data) as { line: string };
        setActiveJobLogs((prev) => [...prev.slice(-400), data.line]);
      } catch {
        // ignore
      }
    });

    es.addEventListener("done", () => {
      es.close();
      refreshJobs();
    });

    es.onerror = () => {
      es.close();
    };

    return () => {
      cancelled = true;
      es.close();
    };
  }, [activeJobId, refreshJobs]);

  const submitJob = useCallback(async (params: Record<string, unknown>, label?: string) => {
    const res = await api.createJob(params, label);
    setJobs((prev) => [res.job, ...prev]);
    setActiveJobId(res.job.id);
    setActiveJobLogs([]);
    return res.job;
  }, []);

  const cancelJob = useCallback(async (jobId: string) => {
    const res = await api.cancelJob(jobId);
    setJobs((prev) => prev.map((j) => (j.id === jobId ? res.job : j)));
  }, []);

  const deleteJob = useCallback(
    async (jobId: string, deleteFiles = false) => {
      await api.deleteJob(jobId, deleteFiles);
      setJobs((prev) => prev.filter((j) => j.id !== jobId));
      if (activeJobId === jobId) setActiveJobId(null);
    },
    [activeJobId]
  );

  const recallFromJob = useCallback((job: JobRecord) => {
    const target = kindToWorkspace(job.kind);
    if (typeof job.params.model === "string" && job.params.model) {
      setActiveModelPathState(job.params.model);
    }
    setRecallPayload({ kind: job.kind, params: job.params, nonce: Date.now() });
    setWorkspace(target);
  }, []);

  const activeModel = useMemo(
    () => models.find((m) => m.path === activeModelPath) || null,
    [models, activeModelPath]
  );

  const activeJob = useMemo(
    () => jobs.find((j) => j.id === activeJobId) || null,
    [jobs, activeJobId]
  );

  const value: StudioContextValue = {
    theme,
    toggleTheme,
    workspace,
    setWorkspace,
    systemInfo,
    models,
    refreshModels,
    activeModelPath,
    setActiveModelPath,
    activeModel,
    jobs,
    refreshJobs,
    activeJobId,
    setActiveJobId,
    activeJob,
    activeJobLogs,
    drawerOpen,
    setDrawerOpen,
    submitJob,
    cancelJob,
    deleteJob,
    recallPayload,
    recallFromJob,
  };

  return <StudioContext.Provider value={value}>{children}</StudioContext.Provider>;
};

export function useStudio(): StudioContextValue {
  const ctx = useContext(StudioContext);
  if (!ctx) throw new Error("useStudio must be used within StudioProvider");
  return ctx;
}
