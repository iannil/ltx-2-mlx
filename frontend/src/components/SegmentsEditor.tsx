import React from "react";
import { Plus, Trash2 } from "lucide-react";
import type { SegmentItem } from "../types";

interface Props {
  segments: SegmentItem[];
  onChange: (segments: SegmentItem[]) => void;
}

export const SegmentsEditor: React.FC<Props> = ({ segments, onChange }) => {
  const addSegment = () => onChange([...segments, { prompt: "", frames: null }]);
  const update = (idx: number, patch: Partial<SegmentItem>) =>
    onChange(segments.map((s, i) => (i === idx ? { ...s, ...patch } : s)));
  const remove = (idx: number) => onChange(segments.filter((_, i) => i !== idx));

  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between">
        <div>
          <span className="text-[12.5px] font-medium">时间轴分段提示词 (Prompt Relay · --segment)</span>
          <div className="text-[11px]" style={{ color: "var(--text-tertiary)" }}>
            按时间顺序在不同段落切换画面描述（留空则仅使用主提示词）
          </div>
        </div>
        <button type="button" onClick={addSegment} className="apple-btn-secondary !py-1 !px-2.5 !text-[11.5px]">
          <Plus className="w-3.5 h-3.5" />
          添加分段
        </button>
      </div>

      {segments.map((seg, i) => (
        <div key={i} className="flex items-center gap-2">
          <span className="text-[11px] font-mono-num w-5 text-center" style={{ color: "var(--text-tertiary)" }}>
            #{i + 1}
          </span>
          <input
            type="text"
            value={seg.prompt}
            onChange={(e) => update(i, { prompt: e.target.value })}
            placeholder="本段提示词..."
            className="apple-input flex-1 !py-1.5 !text-[12.5px]"
          />
          <input
            type="number"
            min={1}
            value={seg.frames ?? ""}
            onChange={(e) => update(i, { frames: e.target.value ? Number(e.target.value) : null })}
            placeholder="帧数(可选)"
            className="apple-input w-[96px] font-mono-num !py-1.5 !text-[12px]"
          />
          <button type="button" onClick={() => remove(i)} className="apple-btn-secondary !p-1.5" title="移除">
            <Trash2 className="w-3.5 h-3.5" />
          </button>
        </div>
      ))}
    </div>
  );
};
