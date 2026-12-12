import React, { useEffect, useMemo, useState } from "react";
import { Code2, Play, Save, Terminal } from "lucide-react";
import { api } from "../api/client";
import { CliPreviewCard } from "../components/CliPreviewCard";
import { ResultPanel } from "../components/ResultPanel";
import { useStudio } from "../store/studio";
import type { TrainingConfigItem } from "../types";

type TrainStep = "slice" | "preprocess" | "train";

export const TrainWorkspace: React.FC = () => {
  const { activeModelPath, submitJob } = useStudio();
  const [step, setStep] = useState<TrainStep>("train");
  const [showYaml, setShowYaml] = useState(false);
  const [showCli, setShowCli] = useState(false);

  // Step 1: Slice
  const [sliceSources, setSliceSources] = useState("");
  const [sliceOutput, setSliceOutput] = useState("./clips");
  const [sliceInterval, setSliceInterval] = useState(4.0);
  const [sliceRes, setSliceRes] = useState("384x384");
  const [sliceCaption, setSliceCaption] = useState("");

  // Step 2: Preprocess
  const [preVideos, setPreVideos] = useState("./clips");
  const [preOutput, setPreOutput] = useState("./data");
  const [preWithAudio, setPreWithAudio] = useState(false);
  const [preRefVideos, setPreRefVideos] = useState("");

  // Step 3: Train
  const [configs, setConfigs] = useState<TrainingConfigItem[]>([]);
  const [selectedConfigName, setSelectedConfigName] = useState("");
  const [selectedConfigPath, setSelectedConfigPath] = useState("");
  const [yamlText, setYamlText] = useState("");
  const [saveName, setSaveName] = useState("custom_lora.yaml");
  const [trainLowRam, setTrainLowRam] = useState(true);
  const [saveMsg, setSaveMsg] = useState<string | null>(null);

  const [isValid, setIsValid] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const loadConfigs = async () => {
    try {
      const res = await api.listTrainingConfigs();
      setConfigs(res.configs);
      if (res.configs.length > 0 && !selectedConfigName) {
        await selectConfig(res.configs[0].name);
      }
    } catch {
      // ignore
    }
  };

  const selectConfig = async (name: string) => {
    setSelectedConfigName(name);
    try {
      const detail = await api.readTrainingConfig(name);
      setSelectedConfigPath(detail.path);
      setYamlText(detail.yaml_text);
      setSaveName(name);
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    loadConfigs();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleSaveYaml = async () => {
    setSaveMsg(null);
    setErr(null);
    try {
      const res = await api.saveTrainingConfig(saveName, yamlText);
      setSelectedConfigPath(res.path);
      setSelectedConfigName(res.name);
      setSaveMsg(`已保存配置：${res.name}`);
      await loadConfigs();
    } catch (e) {
      setErr(e instanceof Error ? e.message : "保存 YAML 失败");
    }
  };

  const params = useMemo(() => {
    if (step === "slice") {
      const srcs = sliceSources.split("\n").map((s) => s.trim()).filter(Boolean);
      const out: Record<string, unknown> = {
        kind: "slice",
        sources: srcs.length > 0 ? srcs : ["./raw_footage"],
        output: sliceOutput || "./clips",
        interval: sliceInterval,
        res: sliceRes,
        fps: 24,
      };
      if (sliceCaption.trim()) out.caption_template = sliceCaption.trim();
      return out;
    }
    if (step === "preprocess") {
      const out: Record<string, unknown> = {
        kind: "preprocess",
        model: activeModelPath,
        videos: preVideos || "./clips",
        captions: preVideos || "./clips",
        output: preOutput || "./data",
        max_frames: 97,
        with_audio: preWithAudio,
      };
      if (preRefVideos.trim()) out.reference_videos = preRefVideos.trim();
      return out;
    }
    return {
      kind: "train",
      config: selectedConfigPath || "packages/ltx-trainer/configs/lora_t2v.yaml",
      low_ram: trainLowRam,
    };
  }, [
    step,
    sliceSources,
    sliceOutput,
    sliceInterval,
    sliceRes,
    sliceCaption,
    activeModelPath,
    preVideos,
    preOutput,
    preWithAudio,
    preRefVideos,
    selectedConfigPath,
    trainLowRam,
  ]);

  const handleSubmit = async () => {
    setSubmitting(true);
    setErr(null);
    try {
      await submitJob(params);
    } catch (e) {
      setErr(e instanceof Error ? e.message : "提交失败");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="max-w-4xl mx-auto space-y-5 pb-10">
      <div className="flex items-center justify-between flex-wrap gap-3">
        <div>
          <h1 className="text-[20px] font-semibold tracking-tight m-0">LoRA 训练</h1>
          <p className="text-[12.5px] mt-0.5 m-0" style={{ color: "var(--text-secondary)" }}>
            按顺序完成切片、预处理与微调，即可训练专属画风或音视频 LoRA
          </p>
        </div>
        <div className="apple-segmented">
          <button type="button" onClick={() => setStep("slice")} className={`apple-segmented-item ${step === "slice" ? "active" : ""}`}>
            1. 切片素材
          </button>
          <button type="button" onClick={() => setStep("preprocess")} className={`apple-segmented-item ${step === "preprocess" ? "active" : ""}`}>
            2. 数据预处理
          </button>
          <button type="button" onClick={() => setStep("train")} className={`apple-segmented-item ${step === "train" ? "active" : ""}`}>
            3. 启动训练
          </button>
        </div>
      </div>

      <ResultPanel compact />

      <div className="apple-card p-4 space-y-4">
        {step === "slice" && (
          <>
            <textarea
              rows={2}
              value={sliceSources}
              onChange={(e) => setSliceSources(e.target.value)}
              placeholder="输入原始长视频路径或目录（每行一个）..."
              className="apple-input font-mono-num"
            />
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <input type="text" value={sliceOutput} onChange={(e) => setSliceOutput(e.target.value)} placeholder="输出切片目录 (如 ./clips)" className="apple-input font-mono-num" />
              <input type="text" value={sliceCaption} onChange={(e) => setSliceCaption(e.target.value)} placeholder="统一画面描述模板 (可选)" className="apple-input" />
            </div>
            <div className="flex items-center flex-wrap gap-3">
              <div className="apple-segmented">
                {[2, 4, 6].map((sec) => (
                  <button key={sec} type="button" onClick={() => setSliceInterval(sec)} className={`apple-segmented-item !py-1 !px-2.5 !text-[12px] ${sliceInterval === sec ? "active" : ""}`}>
                    每段 {sec} 秒
                  </button>
                ))}
              </div>
              <div className="apple-segmented">
                {["384x384", "512x512", "768x512"].map((r) => (
                  <button key={r} type="button" onClick={() => setSliceRes(r)} className={`apple-segmented-item !py-1 !px-2.5 !text-[12px] font-mono-num ${sliceRes === r ? "active" : ""}`}>
                    {r}
                  </button>
                ))}
              </div>
            </div>
          </>
        )}

        {step === "preprocess" && (
          <>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <input type="text" value={preVideos} onChange={(e) => setPreVideos(e.target.value)} placeholder="切片视频目录 (如 ./clips)" className="apple-input font-mono-num" />
              <input type="text" value={preOutput} onChange={(e) => setPreOutput(e.target.value)} placeholder="预处理输出目录 (如 ./data)" className="apple-input font-mono-num" />
            </div>
            <div className="flex items-center justify-between flex-wrap gap-3">
              <label className="inline-flex items-center gap-2 text-[12.5px] cursor-pointer">
                <input type="checkbox" checked={preWithAudio} onChange={(e) => setPreWithAudio(e.target.checked)} />
                <span>同时编码音频 (训练音视频联合 LoRA)</span>
              </label>
              <input
                type="text"
                value={preRefVideos}
                onChange={(e) => setPreRefVideos(e.target.value)}
                placeholder="V2V 参考视频目录 (可选)"
                className="apple-input w-60 font-mono-num !py-1.5 !text-[12px]"
              />
            </div>
          </>
        )}

        {step === "train" && (
          <>
            <div className="space-y-2">
              <div className="text-[12.5px] font-medium">选择训练预设模板</div>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
                {configs.map((c) => {
                  const active = c.name === selectedConfigName;
                  const friendly = c.name.includes("t2v")
                    ? "文生视频 LoRA"
                    : c.name.includes("v2v")
                      ? "视频控制 IC-LoRA"
                      : c.name.includes("av")
                        ? "音视频联合 LoRA"
                        : c.name;
                  return (
                    <button
                      key={c.path}
                      type="button"
                      onClick={() => selectConfig(c.name)}
                      className="p-3 rounded-[11px] text-left cursor-pointer transition-all"
                      style={{
                        background: active ? "var(--accent-soft)" : "var(--bg-subtle)",
                        border: `1px solid ${active ? "var(--accent)" : "var(--border-hairline)"}`,
                      }}
                    >
                      <div className="text-[13px] font-semibold" style={{ color: active ? "var(--accent)" : "var(--text-primary)" }}>
                        {friendly}
                      </div>
                      <div className="text-[11px] font-mono-num truncate mt-0.5" style={{ color: "var(--text-tertiary)" }}>
                        {c.name}
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>

            {showYaml && (
              <div className="space-y-2 pt-1">
                <div className="flex items-center justify-between gap-2">
                  <input type="text" value={saveName} onChange={(e) => setSaveName(e.target.value)} className="apple-input w-48 font-mono-num !py-1 !text-[12px]" />
                  <button type="button" onClick={handleSaveYaml} className="apple-btn-secondary !py-1 !px-3 !text-[12px]">
                    <Save className="w-3.5 h-3.5" />
                    保存 YAML
                  </button>
                </div>
                <textarea
                  rows={10}
                  value={yamlText}
                  onChange={(e) => setYamlText(e.target.value)}
                  spellCheck={false}
                  className="apple-input font-mono-num !text-[12px] leading-relaxed"
                />
                {saveMsg && <div className="text-[12px] text-[#34c759]">{saveMsg}</div>}
              </div>
            )}
          </>
        )}

        <div className="flex items-center justify-between flex-wrap gap-2 pt-1">
          <div className="flex items-center gap-2">
            {step === "train" && (
              <>
                <button
                  type="button"
                  onClick={() => setTrainLowRam((v) => !v)}
                  className="apple-btn-secondary !py-1.5 !px-2.5 !text-[12px]"
                  style={trainLowRam ? { borderColor: "var(--accent)", color: "var(--accent)" } : undefined}
                >
                  梯度检查点 (--low-ram)
                </button>
                <button
                  type="button"
                  onClick={() => setShowYaml((s) => !s)}
                  className="apple-btn-secondary !py-1.5 !px-2.5 !text-[12px]"
                  style={showYaml ? { borderColor: "var(--accent)", color: "var(--accent)" } : undefined}
                >
                  <Code2 className="w-3.5 h-3.5" />
                  <span>{showYaml ? "收起 YAML" : "编辑 YAML"}</span>
                </button>
              </>
            )}
            <button
              type="button"
              onClick={() => setShowCli((s) => !s)}
              className="apple-btn-secondary !py-1.5 !px-2.5 !text-[12px]"
            >
              <Terminal className="w-3.5 h-3.5" />
              <span>CLI</span>
            </button>
          </div>

          <button
            type="button"
            onClick={handleSubmit}
            disabled={submitting || !isValid || (step === "preprocess" && !activeModelPath)}
            className="apple-btn-primary !px-5"
          >
            <Play className="w-4 h-4" />
            <span>{step === "slice" ? "开始切片" : step === "preprocess" ? "开始预处理" : "启动训练"}</span>
          </button>
        </div>
        {err && <div className="text-[12px] text-[#ff3b30]">{err}</div>}
      </div>

      {showCli && <CliPreviewCard params={params} onValidityChange={setIsValid} />}
    </div>
  );
};
