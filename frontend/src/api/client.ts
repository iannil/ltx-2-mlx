import type {
  CommandPreviewResponse,
  JobRecord,
  MediaProbeResult,
  ModelPackInfo,
  SystemInfo,
  TrainingConfigDetail,
  TrainingConfigItem,
} from "../types";

async function jsonFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      if (body?.detail?.errors && Array.isArray(body.detail.errors)) {
        detail = body.detail.errors.join("; ");
      } else if (typeof body?.detail === "string") {
        detail = body.detail;
      }
    } catch {
      // ignore json parse error
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export const api = {
  getSystemInfo: () => jsonFetch<SystemInfo>("/api/system/info"),

  listModels: () => jsonFetch<{ models: ModelPackInfo[] }>("/api/models"),

  inspectModel: (path_or_repo: string, save = false) =>
    jsonFetch<{ model: ModelPackInfo }>("/api/models/inspect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path_or_repo, save }),
    }),

  uploadMedia: async (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return jsonFetch<{ path: string; url: string; probe: MediaProbeResult }>("/api/media/upload", {
      method: "POST",
      body: form,
    });
  },

  probeMedia: (path: string) =>
    jsonFetch<{ probe: MediaProbeResult }>("/api/media/probe", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path }),
    }),

  mediaUrl: (path: string) => `/api/media/file?path=${encodeURIComponent(path)}`,

  previewCommand: (params: Record<string, unknown>) =>
    jsonFetch<CommandPreviewResponse>("/api/jobs/preview-command", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ params }),
    }),

  createJob: (params: Record<string, unknown>, label?: string) =>
    jsonFetch<{ job: JobRecord; warnings: string[] }>("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ params, label }),
    }),

  listJobs: (limit = 100) => jsonFetch<{ jobs: JobRecord[] }>(`/api/jobs?limit=${limit}`),

  getJob: (jobId: string, tail = 200) =>
    jsonFetch<{ job: JobRecord; logs: string[] }>(`/api/jobs/${encodeURIComponent(jobId)}?tail=${tail}`),

  cancelJob: (jobId: string) =>
    jsonFetch<{ job: JobRecord }>(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST" }),

  deleteJob: (jobId: string, deleteFiles = false) =>
    jsonFetch<{ deleted: boolean }>(
      `/api/jobs/${encodeURIComponent(jobId)}?delete_files=${deleteFiles ? "true" : "false"}`,
      { method: "DELETE" }
    ),

  listTrainingConfigs: () => jsonFetch<{ configs: TrainingConfigItem[] }>("/api/training/configs"),

  readTrainingConfig: (name: string) =>
    jsonFetch<TrainingConfigDetail>(`/api/training/configs/${encodeURIComponent(name)}`),

  saveTrainingConfig: (name: string, yaml_text: string) =>
    jsonFetch<TrainingConfigDetail>(`/api/training/configs/${encodeURIComponent(name)}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ yaml_text }),
    }),
};
