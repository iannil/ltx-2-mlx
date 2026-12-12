export type WorkspaceId = "create" | "edit" | "control" | "train" | "library" | "models";

export type JobKind =
  | "generate"
  | "a2v"
  | "retake"
  | "extend"
  | "lipdub"
  | "ic_lora"
  | "hdr_ic_lora"
  | "demosaic"
  | "add_mosaic"
  | "slice"
  | "preprocess"
  | "train"
  | "enhance";

export type JobStatus = "queued" | "running" | "completed" | "failed" | "cancelled" | "interrupted";

export interface ImageAnchor {
  path: string;
  frame_idx: string;
  strength: number;
  binding: "auto" | "replace" | "guide";
  crf?: number | null;
}

export interface LoraItem {
  path: string;
  strength: number;
}

export interface SegmentItem {
  prompt: string;
  frames?: number | null;
}

export interface JobProgress {
  percent: number;
  stage: string;
  step?: number | null;
  total_steps?: number | null;
  loss?: number | null;
  lr?: number | null;
  peak_memory_gb?: number | null;
  message: string;
}

export interface JobRecord {
  id: string;
  kind: JobKind;
  status: JobStatus;
  label: string;
  params: Record<string, unknown>;
  display_command: string;
  output_path?: string | null;
  stepwise_dir?: string | null;
  stepwise_previews: string[];
  enhanced_prompt?: string | null;
  progress: JobProgress;
  error_summary?: string | null;
  exit_code?: number | null;
  created_at: string;
  started_at?: string | null;
  finished_at?: string | null;
}

export interface ModelCapabilities {
  supports_dfr: boolean;
  supports_hdr: boolean;
  supports_auto_duration: boolean;
  supports_diffusion_vae: boolean;
  supports_enhance: boolean;
  supports_teacache: boolean;
  supports_lipdub: boolean;
}

export interface ModelPackInfo {
  id: string;
  name: string;
  path: string;
  source: "local" | "hf_cache" | "bookmark" | "remote";
  version: "2.5" | "2.3" | "unknown";
  quantization: string;
  size_gb: number;
  file_count: number;
  files: string[];
  capabilities: ModelCapabilities;
}

export interface MediaProbeResult {
  exists: boolean;
  path: string;
  kind: "video" | "audio" | "image" | "unknown";
  size_bytes: number;
  width?: number | null;
  height?: number | null;
  fps?: number | null;
  duration?: number | null;
  num_frames?: number | null;
  latent_frames?: number | null;
  has_audio: boolean;
}

export interface SystemInfo {
  os: string;
  arch: string;
  chip: string;
  memory_gb: number | null;
  ffmpeg: boolean;
  ffprobe: boolean;
  extras: {
    trainer: boolean;
    hdr: boolean;
    demosaic_onnx: boolean;
  };
  repo_root: string;
  data_dir: string;
}

export interface CommandPreviewResponse {
  valid: boolean;
  command: string;
  argv: string[];
  env_overrides: Record<string, string>;
  output_path?: string | null;
  warnings: string[];
  errors: string[];
}

export interface TrainingConfigItem {
  name: string;
  path: string;
  source: "preset" | "user";
}

export interface TrainingConfigDetail {
  name: string;
  path: string;
  yaml_text: string;
  parsed: Record<string, unknown>;
}
