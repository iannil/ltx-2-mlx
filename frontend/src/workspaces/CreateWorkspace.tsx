import React, { useEffect, useMemo, useRef, useState } from "react";
import { ImagePlus, Play, SlidersHorizontal, Sparkles, Terminal, Wand2, X } from "lucide-react";
import { api } from "../api/client";
import { CliPreviewCard } from "../components/CliPreviewCard";
import { ResultPanel } from "../components/ResultPanel";
import { SegmentsEditor } from "../components/SegmentsEditor";
import { useStudio } from "../store/studio";
import type { ImageAnchor, LoraItem, SegmentItem } from "../types";

type GenMode = "distilled" | "two-stage" | "two-stages-hq" | "one-stage" | "dfr";

const SAMPLE_PROMPTS = [
  {
    title: "日落海浪",
    prompt: "A golden sunset over the Pacific ocean, gentle waves crashing against dark coastal cliffs, cinematic camera pan, soothing ocean sound",
  },
  {
    title: "雨夜东京小猫",
    prompt: "A ginger cat walking slowly along a rain-slicked neon alley in Tokyo at night, soft bokeh reflections on wet pavement, ambient city rain",
  },
  {
    title: "古木门开启",
    prompt: "A heavy carved wooden door slowly creaks open into a sunlit dusty library, floating dust motes, warm volumetric light rays",
  },
  {
    title: "极光雪山",
    prompt: "Emerald northern lights dancing across a starry arctic sky above snow-covered mountain peaks, gentle wind sound, time-lapse feel",
  },
];

const ASPECT_PRESETS = [
  { id: "landscape", label: "横屏", w: 768, h: 512 },
  { id: "portrait", label: "竖屏", w: 512, h: 768 },
  { id: "hd", label: "宽屏 HD", w: 1280, h: 704 },
  { id: "fhd", label: "1080p", w: 1920, h: 1024 },
];

const DURATION_PRESETS = [
  { label: "2秒", frames: 49 },
  { label: "4秒", frames: 97 },
  { label: "5秒", frames: 121 },
  { label: "8秒", frames: 193 },
];

const MODE_PRESETS: { id: GenMode; label: string; desc: string; only25?: boolean }[] = [
  { id: "distilled", label: "极速", desc: "8+3 步蒸馏，最快出片" },
  { id: "two-stage", label: "标准高清", desc: "默认推荐画质" },
  { id: "two-stages-hq", label: "极致画质", desc: "二阶采样，细节更稳" },
  { id: "dfr", label: "细节超分", desc: "LTX-2.5 DFR 增强", only25: true },
];

export const CreateWorkspace: React.FC = () => {
  const { activeModelPath, activeModel, submitJob, recallPayload } = useStudio();

  const [mode, setMode] = useState<GenMode>("distilled");
  const [prompt, setPrompt] = useState("");
  const [width, setWidth] = useState(768);
  const [height, setHeight] = useState(512);
  const [frames, setFrames] = useState(97);
  const [autoDuration, setAutoDuration] = useState(false);
  const [autoDurationRange, setAutoDurationRange] = useState("1:20");
  const [frameRate, setFrameRate] = useState(24);
  const [seed, setSeed] = useState(-1);

  // Simple First / Last frame pickers
  const [showKeyframes, setShowKeyframes] = useState(false);
  const [startImage, setStartImage] = useState("");
  const [endImage, setEndImage] = useState("");
  const startFileRef = useRef<HTMLInputElement | null>(null);
  const endFileRef = useRef<HTMLInputElement | null>(null);

  // Pro drawer
  const [showPro, setShowPro] = useState(false);
  const [showCli, setShowCli] = useState(false);

  // Advanced state
  const [segments, setSegments] = useState<SegmentItem[]>([]);
  const [loras, setLoras] = useState<LoraItem[]>([]);
  const [stage1Steps, setStage1Steps] = useState("");
  const [stage2Steps, setStage2Steps] = useState("");
  const [cfgScale, setCfgScale] = useState("");
  const [stgScale, setStgScale] = useState("");
  const [negativePrompt, setNegativePrompt] = useState("");
  const [nag, setNag] = useState(false);
  const [detailingLora, setDetailingLora] = useState("");
  const [spatialUpscalings, setSpatialUpscalings] = useState<1 | 2>(1);
  const [temporalUpscalings, setTemporalUpscalings] = useState<0 | 1 | 2>(0);
  const [videoDecoder, setVideoDecoder] = useState<"conv" | "diffusion">("conv");
  const [refineAudio, setRefineAudio] = useState(false);
  const [noAudio, setNoAudio] = useState(false);
  const [lowRam, setLowRam] = useState(false);
  const [tileSpatial, setTileSpatial] = useState("");
  const [tileFrames, setTileFrames] = useState("");
  const [enableTeacache, setEnableTeacache] = useState(false);
  const [computeDtype, setComputeDtype] = useState<"default" | "float16">("default");
  const [stepwisePreview, setStepwisePreview] = useState(false);

  const [isValid, setIsValid] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [submitErr, setSubmitErr] = useState<string | null>(null);

  const is25 = activeModel?.version === "2.5";
  const is23 = activeModel?.version === "2.3";
  const isDistilledFamily = mode === "distilled" || mode === "dfr";

  useEffect(() => {
    if (!recallPayload || recallPayload.kind !== "generate") return;
    const p = recallPayload.params;
    if (typeof p.mode === "string") setMode(p.mode as GenMode);
    if (typeof p.prompt === "string") setPrompt(p.prompt);
    if (typeof p.width === "number") setWidth(p.width);
    if (typeof p.height === "number") setHeight(p.height);
    if (typeof p.frames === "number") setFrames(p.frames);
    if (typeof p.auto_duration === "boolean") setAutoDuration(p.auto_duration);
    if (typeof p.frame_rate === "number") setFrameRate(p.frame_rate);
    if (typeof p.seed === "number") setSeed(p.seed);
    if (Array.isArray(p.images) && p.images.length > 0) {
      const imgs = p.images as ImageAnchor[];
      setShowKeyframes(true);
      const first = imgs.find((i) => i.frame_idx === "0") || imgs[0];
      const last = imgs.find((i) => i.frame_idx === "last" || i.frame_idx === "-1");
      setStartImage(first?.path || "");
      setEndImage(last?.path || "");
    }
    if (typeof p.low_ram === "boolean") setLowRam(p.low_ram);
  }, [recallPayload]);

  const uploadFrame = async (file: File, which: "start" | "end") => {
    const res = await api.uploadMedia(file);
    if (which === "start") setStartImage(res.path);
    else setEndImage(res.path);
  };

  const params = useMemo(() => {
    const images: ImageAnchor[] = [];
    if (startImage.trim()) {
      images.push({
        path: startImage.trim(),
        frame_idx: "0",
        strength: 1.0,
        binding: endImage.trim() && mode === "two-stage" ? "guide" : "auto",
      });
    }
    if (endImage.trim()) {
      images.push({
        path: endImage.trim(),
        frame_idx: "last",
        strength: 1.0,
        binding: "guide",
      });
    }

    const out: Record<string, unknown> = {
      kind: "generate",
      mode,
      model: activeModelPath,
      prompt: prompt || "A cinematic shot",
      width,
      height,
      frame_rate: frameRate,
      seed,
      auto_duration: is25 ? autoDuration : false,
      auto_duration_range: autoDurationRange,
      frames: is25 && autoDuration ? null : frames,
      images,
      segments: segments.filter((s) => s.prompt.trim()),
      loras: loras.filter((l) => l.path.trim()),
      low_ram: lowRam,
      no_audio: noAudio,
      video_decoder: videoDecoder,
      compute_dtype: computeDtype,
      stepwise_preview: stepwisePreview,
    };
    if (mode === "one-stage" && stage1Steps) out.steps = Number(stage1Steps);
    if (mode !== "one-stage") {
      if (stage1Steps) out.stage1_steps = Number(stage1Steps);
      if (stage2Steps) out.stage2_steps = Number(stage2Steps);
    }
    if (!isDistilledFamily) {
      if (cfgScale) out.cfg_scale = Number(cfgScale);
      if (stgScale) out.stg_scale = Number(stgScale);
      if (negativePrompt.trim()) out.negative_prompt = negativePrompt;
      if (enableTeacache && !is25) out.enable_teacache = true;
    } else if (nag) {
      out.nag = true;
      if (negativePrompt.trim()) out.negative_prompt = negativePrompt;
    }
    if (mode === "two-stage" && (refineAudio || (startImage && endImage))) out.refine_audio = true;
    if (mode === "dfr") {
      if (detailingLora.trim()) out.detailing_lora = detailingLora.trim();
      out.spatial_upscalings = spatialUpscalings;
      out.temporal_upscalings = temporalUpscalings;
    }
    if (tileSpatial) out.tile_spatial = Number(tileSpatial);
    if (tileFrames) out.tile_frames = Number(tileFrames);
    return out;
  }, [
    mode,
    activeModelPath,
    prompt,
    width,
    height,
    frameRate,
    seed,
    is25,
    autoDuration,
    autoDurationRange,
    frames,
    startImage,
    endImage,
    segments,
    loras,
    lowRam,
    noAudio,
    videoDecoder,
    computeDtype,
    stepwisePreview,
    stage1Steps,
    stage2Steps,
    isDistilledFamily,
    cfgScale,
    stgScale,
    negativePrompt,
    enableTeacache,
    nag,
    refineAudio,
    detailingLora,
    spatialUpscalings,
    temporalUpscalings,
    tileSpatial,
    tileFrames,
  ]);

  const handleSubmit = async () => {
    if (!prompt.trim()) {
      setSubmitErr("先输入一句画面描述吧");
      return;
    }
    setSubmitting(true);
    setSubmitErr(null);
    try {
      await submitJob({ ...params, prompt: prompt.trim() });
    } catch (e) {
      setSubmitErr(e instanceof Error ? e.message : "提交失败");
    } finally {
      setSubmitting(false);
    }
  };

  const handleEnhance = async () => {
    if (!prompt.trim()) return;
    setSubmitting(true);
    try {
      await submitJob(
        {
          kind: "enhance",
          model: activeModelPath,
          prompt: prompt.trim(),
          mode: startImage ? "i2v" : "t2v",
          seed: 10,
        },
        `AI 扩写: ${prompt.slice(0, 28)}`
      );
    } catch (e) {
      setSubmitErr(e instanceof Error ? e.message : "扩写失败");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="max-w-4xl mx-auto space-y-5 pb-10">
      {/* Main Visual Stage */}
      <ResultPanel emptyPrompts={SAMPLE_PROMPTS} onPickPrompt={setPrompt} />

      {/* Clean Composer Card */}
      <div className="apple-card p-4 space-y-3.5">
        {/* Prompt Box */}
        <div className="relative">
          <textarea
            rows={3}
            value={prompt}
            onChange={(e) => {
              setPrompt(e.target.value);
              if (submitErr) setSubmitErr(null);
            }}
            placeholder="描述你想生成的视频画面与声音，例如：夕阳下的海浪拍打礁石，电影感慢摇镜头..."
            className="apple-input !text-[14px] !py-3 !px-3.5 resize-none !border-transparent focus:!border-[var(--accent)]"
            style={{ background: "var(--bg-subtle)" }}
          />
          {!is25 && prompt.trim() && (
            <button
              type="button"
              onClick={handleEnhance}
              disabled={submitting}
              title="使用 Gemma 3 AI 扩写提示词"
              className="apple-btn-secondary !py-1 !px-2.5 !text-[11.5px] absolute right-2.5 bottom-2.5"
            >
              <Wand2 className="w-3.5 h-3.5" />
              <span>AI 扩写</span>
            </button>
          )}
        </div>

        {/* Optional Visual First / Last Frame Strip */}
        {showKeyframes && (
          <div className="grid grid-cols-2 gap-3 pt-1">
            {[
              { label: "首帧图片 (图生视频)", val: startImage, set: setStartImage, ref: startFileRef, key: "start" as const },
              { label: "尾帧图片 (首尾帧过渡)", val: endImage, set: setEndImage, ref: endFileRef, key: "end" as const },
            ].map((slot) => (
              <div key={slot.key}>
                <input
                  ref={slot.ref}
                  type="file"
                  accept="image/*"
                  className="hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) uploadFrame(f, slot.key);
                    e.target.value = "";
                  }}
                />
                {slot.val ? (
                  <div
                    className="relative rounded-[11px] overflow-hidden h-[88px] flex items-center gap-3 p-2"
                    style={{ background: "var(--bg-subtle)", border: "1px solid var(--border-hairline)" }}
                  >
                    <img
                      src={api.mediaUrl(slot.val)}
                      alt={slot.label}
                      className="h-full aspect-video rounded-lg object-cover bg-black/10"
                    />
                    <div className="min-w-0 flex-1">
                      <div className="text-[12px] font-medium">{slot.label}</div>
                      <div className="text-[11px] truncate" style={{ color: "var(--text-tertiary)" }}>
                        {slot.val.split("/").pop()}
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => slot.set("")}
                      className="apple-btn-secondary !p-1 shrink-0"
                    >
                      <X className="w-3.5 h-3.5" />
                    </button>
                  </div>
                ) : (
                  <button
                    type="button"
                    onClick={() => slot.ref.current?.click()}
                    className="w-full h-[72px] rounded-[11px] flex items-center justify-center gap-2 text-[12.5px] cursor-pointer transition-colors"
                    style={{
                      background: "var(--bg-subtle)",
                      border: "1.5px dashed var(--border-strong)",
                      color: "var(--text-secondary)",
                    }}
                  >
                    <ImagePlus className="w-4 h-4" />
                    <span>{slot.label}</span>
                  </button>
                )}
              </div>
            ))}
          </div>
        )}

        {/* Intuitive Pill Controls Row */}
        <div className="flex items-center justify-between flex-wrap gap-2.5 pt-1">
          <div className="flex items-center flex-wrap gap-2">
            {/* Quality / Mode pills */}
            <div className="apple-segmented">
              {MODE_PRESETS.map((m) => (
                <button
                  key={m.id}
                  type="button"
                  disabled={m.only25 && is23}
                  title={m.desc}
                  onClick={() => setMode(m.id)}
                  className={`apple-segmented-item !py-1 !px-2.5 !text-[12px] ${mode === m.id ? "active" : ""}`}
                >
                  {m.label}
                </button>
              ))}
            </div>

            {/* Aspect Ratio pills */}
            <div className="apple-segmented">
              {ASPECT_PRESETS.map((r) => {
                const active = width === r.w && height === r.h;
                return (
                  <button
                    key={r.id}
                    type="button"
                    onClick={() => {
                      setWidth(r.w);
                      setHeight(r.h);
                    }}
                    className={`apple-segmented-item !py-1 !px-2.5 !text-[12px] ${active ? "active" : ""}`}
                  >
                    {r.label}
                  </button>
                );
              })}
            </div>

            {/* Duration pills */}
            <div className="apple-segmented">
              {DURATION_PRESETS.map((d) => {
                const active = !(is25 && autoDuration) && frames === d.frames;
                return (
                  <button
                    key={d.frames}
                    type="button"
                    onClick={() => {
                      setAutoDuration(false);
                      setFrames(d.frames);
                    }}
                    className={`apple-segmented-item !py-1 !px-2.5 !text-[12px] ${active ? "active" : ""}`}
                  >
                    {d.label}
                  </button>
                );
              })}
              {is25 && (
                <button
                  type="button"
                  onClick={() => setAutoDuration(true)}
                  className={`apple-segmented-item !py-1 !px-2.5 !text-[12px] ${autoDuration ? "active" : ""}`}
                >
                  AI 自动
                </button>
              )}
            </div>
          </div>

          {/* Right action buttons */}
          <div className="flex items-center gap-2 ml-auto">
            <button
              type="button"
              onClick={() => setShowKeyframes((s) => !s)}
              className="apple-btn-secondary !py-1.5 !px-2.5 !text-[12px]"
              style={showKeyframes || startImage || endImage ? { borderColor: "var(--accent)", color: "var(--accent)" } : undefined}
            >
              <ImagePlus className="w-3.5 h-3.5" />
              <span>首尾帧</span>
            </button>

            <button
              type="button"
              onClick={() => setLowRam((v) => !v)}
              title="16–32 GB Mac 推荐开启，流式加载防爆内存"
              className="apple-btn-secondary !py-1.5 !px-2.5 !text-[12px]"
              style={lowRam ? { borderColor: "var(--accent)", color: "var(--accent)" } : undefined}
            >
              <span>低显存</span>
            </button>

            <button
              type="button"
              onClick={() => setShowPro((s) => !s)}
              className="apple-btn-secondary !py-1.5 !px-2.5 !text-[12px]"
              style={showPro ? { borderColor: "var(--accent)", color: "var(--accent)" } : undefined}
            >
              <SlidersHorizontal className="w-3.5 h-3.5" />
              <span>专业</span>
            </button>

            <button
              type="button"
              onClick={handleSubmit}
              disabled={submitting || !isValid || !activeModelPath}
              className="apple-btn-primary !px-5 !py-2"
            >
              {submitting ? <Sparkles className="w-4 h-4 animate-pulse" /> : <Play className="w-4 h-4" />}
              <span>生成视频</span>
            </button>
          </div>
        </div>

        {submitErr && <div className="text-[12px] text-[#ff3b30]">{submitErr}</div>}
      </div>

      {/* Collapsible Pro Settings Panel (hidden by default!) */}
      {showPro && (
        <div className="apple-card p-4 space-y-4">
          <div className="flex items-center justify-between">
            <span className="text-[13px] font-semibold">专业参数设置</span>
            <button
              type="button"
              onClick={() => setShowCli((s) => !s)}
              className="apple-btn-secondary !py-1 !px-2.5 !text-[11.5px]"
            >
              <Terminal className="w-3.5 h-3.5" />
              <span>{showCli ? "隐藏等效 CLI" : "查看等效 CLI"}</span>
            </button>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
            <div>
              <label className="text-[11px] block mb-1" style={{ color: "var(--text-secondary)" }}>
                自定义宽 (-W)
              </label>
              <input type="number" step={64} value={width} onChange={(e) => setWidth(Number(e.target.value))} className="apple-input font-mono-num" />
            </div>
            <div>
              <label className="text-[11px] block mb-1" style={{ color: "var(--text-secondary)" }}>
                自定义高 (-H)
              </label>
              <input type="number" step={64} value={height} onChange={(e) => setHeight(Number(e.target.value))} className="apple-input font-mono-num" />
            </div>
            <div>
              <label className="text-[11px] block mb-1" style={{ color: "var(--text-secondary)" }}>
                帧数 (8k+1)
              </label>
              <input type="number" step={8} value={frames} onChange={(e) => { setAutoDuration(false); setFrames(Number(e.target.value)); }} className="apple-input font-mono-num" />
            </div>
            <div>
              <label className="text-[11px] block mb-1" style={{ color: "var(--text-secondary)" }}>
                帧率 (FPS)
              </label>
              <input type="number" value={frameRate} onChange={(e) => setFrameRate(Number(e.target.value))} className="apple-input font-mono-num" />
            </div>
            <div>
              <label className="text-[11px] block mb-1" style={{ color: "var(--text-secondary)" }}>
                随机种子
              </label>
              <input type="number" value={seed} onChange={(e) => setSeed(Number(e.target.value))} className="apple-input font-mono-num" />
            </div>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            <div>
              <label className="text-[11px] block mb-1" style={{ color: "var(--text-secondary)" }}>
                Stage 1 步数
              </label>
              <input type="number" value={stage1Steps} onChange={(e) => setStage1Steps(e.target.value)} placeholder="默认" className="apple-input font-mono-num" />
            </div>
            <div>
              <label className="text-[11px] block mb-1" style={{ color: "var(--text-secondary)" }}>
                Stage 2 步数
              </label>
              <input type="number" value={stage2Steps} onChange={(e) => setStage2Steps(e.target.value)} placeholder="默认" className="apple-input font-mono-num" />
            </div>
            {!isDistilledFamily ? (
              <>
                <div>
                  <label className="text-[11px] block mb-1" style={{ color: "var(--text-secondary)" }}>CFG Scale</label>
                  <input type="number" step={0.5} value={cfgScale} onChange={(e) => setCfgScale(e.target.value)} placeholder="3.0" className="apple-input font-mono-num" />
                </div>
                <div>
                  <label className="text-[11px] block mb-1" style={{ color: "var(--text-secondary)" }}>STG Scale</label>
                  <input type="number" step={0.5} value={stgScale} onChange={(e) => setStgScale(e.target.value)} placeholder="1.0" className="apple-input font-mono-num" />
                </div>
              </>
            ) : (
              <>
                <div>
                  <label className="text-[11px] block mb-1" style={{ color: "var(--text-secondary)" }}>空间分块</label>
                  <input type="number" value={tileSpatial} onChange={(e) => setTileSpatial(e.target.value)} placeholder="关闭" className="apple-input font-mono-num" />
                </div>
                <div>
                  <label className="text-[11px] block mb-1" style={{ color: "var(--text-secondary)" }}>时间分块</label>
                  <input type="number" value={tileFrames} onChange={(e) => setTileFrames(e.target.value)} placeholder="关闭" className="apple-input font-mono-num" />
                </div>
              </>
            )}
          </div>

          {mode === "dfr" && (
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
              <div>
                <label className="text-[11px] block mb-1" style={{ color: "var(--text-secondary)" }}>DFR 空间超分</label>
                <select value={spatialUpscalings} onChange={(e) => setSpatialUpscalings(Number(e.target.value) as 1 | 2)} className="apple-input">
                  <option value={1}>1× (标准)</option>
                  <option value={2}>2× (全分辨率增强)</option>
                </select>
              </div>
              <div>
                <label className="text-[11px] block mb-1" style={{ color: "var(--text-secondary)" }}>DFR 时间超分</label>
                <select value={temporalUpscalings} onChange={(e) => setTemporalUpscalings(Number(e.target.value) as 0 | 1 | 2)} className="apple-input">
                  <option value={0}>关闭</option>
                  <option value={1}>2× 帧数与帧率</option>
                  <option value={2}>4× 帧数与帧率</option>
                </select>
              </div>
              <div>
                <label className="text-[11px] block mb-1" style={{ color: "var(--text-secondary)" }}>Detailing LoRA (可选)</label>
                <input type="text" value={detailingLora} onChange={(e) => setDetailingLora(e.target.value)} placeholder="默认官方仓库" className="apple-input font-mono-num" />
              </div>
            </div>
          )}

          {/* Negative Prompt */}
          <div className="space-y-1.5">
            <div className="flex items-center justify-between">
              <label className="text-[12px] font-medium">负向提示词</label>
              {isDistilledFamily && (
                <label className="inline-flex items-center gap-1.5 text-[12px] cursor-pointer">
                  <input type="checkbox" checked={nag} onChange={(e) => setNag(e.target.checked)} />
                  <span>启用 NAG (蒸馏负向引导)</span>
                </label>
              )}
            </div>
            <input
              type="text"
              value={negativePrompt}
              onChange={(e) => setNegativePrompt(e.target.value)}
              disabled={isDistilledFamily && !nag}
              placeholder={isDistilledFamily && !nag ? "蒸馏模式需先勾选右侧 NAG" : "不想出现的画面元素..."}
              className="apple-input"
            />
          </div>

          <SegmentsEditor segments={segments} onChange={setSegments} />

          {/* Toggles */}
          <div className="flex flex-wrap gap-x-5 gap-y-2 text-[12.5px]">
            <label className="inline-flex items-center gap-1.5 cursor-pointer">
              <input type="checkbox" checked={computeDtype === "float16"} onChange={(e) => setComputeDtype(e.target.checked ? "float16" : "default")} />
              <span>Float16 加速</span>
            </label>
            <label className="inline-flex items-center gap-1.5 cursor-pointer">
              <input type="checkbox" checked={stepwisePreview} onChange={(e) => setStepwisePreview(e.target.checked)} />
              <span>过程动态预览 (WebP)</span>
            </label>
            <label className="inline-flex items-center gap-1.5 cursor-pointer">
              <input type="checkbox" checked={noAudio} onChange={(e) => setNoAudio(e.target.checked)} />
              <span>静音输出</span>
            </label>
            {is25 && (
              <label className="inline-flex items-center gap-1.5 cursor-pointer">
                <input type="checkbox" checked={videoDecoder === "diffusion"} onChange={(e) => setVideoDecoder(e.target.checked ? "diffusion" : "conv")} />
                <span>Diffusion 锐利解码器</span>
              </label>
            )}
            {mode === "two-stage" && (
              <label className="inline-flex items-center gap-1.5 cursor-pointer">
                <input type="checkbox" checked={refineAudio} onChange={(e) => setRefineAudio(e.target.checked)} />
                <span>精修音频</span>
              </label>
            )}
            {!isDistilledFamily && !is25 && (
              <label className="inline-flex items-center gap-1.5 cursor-pointer">
                <input type="checkbox" checked={enableTeacache} onChange={(e) => setEnableTeacache(e.target.checked)} />
                <span>TeaCache 加速</span>
              </label>
            )}
            {is25 && autoDuration && (
              <div className="inline-flex items-center gap-1.5">
                <span style={{ color: "var(--text-secondary)" }}>自动时长范围(秒)</span>
                <input type="text" value={autoDurationRange} onChange={(e) => setAutoDurationRange(e.target.value)} className="apple-input w-20 !py-0.5 font-mono-num" />
              </div>
            )}
          </div>

          {/* Extra LoRA */}
          <div className="space-y-1.5">
            <div className="flex items-center justify-between">
              <span className="text-[12px] font-medium">附加 LoRA</span>
              <button type="button" onClick={() => setLoras([...loras, { path: "", strength: 1.0 }])} className="apple-btn-secondary !py-1 !px-2 !text-[11px]">
                + 添加 LoRA
              </button>
            </div>
            {loras.map((l, idx) => (
              <div key={idx} className="flex items-center gap-2">
                <input type="text" value={l.path} onChange={(e) => setLoras(loras.map((it, i) => (i === idx ? { ...it, path: e.target.value } : it)))} placeholder=".safetensors 路径或 HF Repo" className="apple-input flex-1 font-mono-num !text-[12px]" />
                <input type="number" step={0.1} value={l.strength} onChange={(e) => setLoras(loras.map((it, i) => (i === idx ? { ...it, strength: Number(e.target.value) } : it)))} className="apple-input w-20 font-mono-num !text-[12px]" />
              </div>
            ))}
          </div>

          {showCli && <CliPreviewCard params={params} onValidityChange={setIsValid} />}
        </div>
      )}
    </div>
  );
};
