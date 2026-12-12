import React, { useRef } from "react";
import { ImagePlus, Trash2 } from "lucide-react";
import { api } from "../api/client";
import type { ImageAnchor } from "../types";

interface Props {
  images: ImageAnchor[];
  onChange: (images: ImageAnchor[]) => void;
  title?: string;
}

export const ImageAnchorsEditor: React.FC<Props> = ({ images, onChange, title = "参考图 / 首尾帧锚点 (--image)" }) => {
  const fileRef = useRef<HTMLInputElement | null>(null);

  const addEmpty = () => {
    const nextIdx = images.length === 0 ? "0" : "last";
    onChange([...images, { path: "", frame_idx: nextIdx, strength: 1.0, binding: "auto" }]);
  };

  const handleUpload = async (file: File) => {
    const res = await api.uploadMedia(file);
    const nextIdx = images.length === 0 ? "0" : "last";
    onChange([...images, { path: res.path, frame_idx: nextIdx, strength: 1.0, binding: "auto" }]);
  };

  const updateItem = (idx: number, patch: Partial<ImageAnchor>) => {
    onChange(images.map((item, i) => (i === idx ? { ...item, ...patch } : item)));
  };

  const removeItem = (idx: number) => {
    onChange(images.filter((_, i) => i !== idx));
  };

  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between">
        <span className="text-[12.5px] font-medium">{title}</span>
        <div className="flex items-center gap-1.5">
          <input
            ref={fileRef}
            type="file"
            accept="image/*"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) handleUpload(f);
              e.target.value = "";
            }}
          />
          <button
            type="button"
            onClick={() => fileRef.current?.click()}
            className="apple-btn-secondary !py-1 !px-2.5 !text-[11.5px]"
          >
            <ImagePlus className="w-3.5 h-3.5" />
            上传图片
          </button>
          <button type="button" onClick={addEmpty} className="apple-btn-secondary !py-1 !px-2.5 !text-[11.5px]">
            + 手动路径
          </button>
        </div>
      </div>

      {images.length > 0 && (
        <div className="space-y-2">
          {images.map((img, i) => (
            <div
              key={i}
              className="p-2.5 rounded-[10px] space-y-2"
              style={{ background: "var(--bg-subtle)", border: "1px solid var(--border-hairline)" }}
            >
              <div className="flex items-center gap-2">
                <input
                  type="text"
                  value={img.path}
                  onChange={(e) => updateItem(i, { path: e.target.value })}
                  placeholder="图片路径 (如 start.png)"
                  className="apple-input flex-1 font-mono-num !text-[12px] !py-1.5"
                />
                <button
                  type="button"
                  onClick={() => removeItem(i)}
                  className="apple-btn-secondary !p-1.5"
                  title="移除"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
              <div className="grid grid-cols-3 gap-2">
                <div>
                  <label className="text-[11px] block mb-0.5" style={{ color: "var(--text-secondary)" }}>
                    帧位 (0 / last / 帧号)
                  </label>
                  <input
                    type="text"
                    value={img.frame_idx}
                    onChange={(e) => updateItem(i, { frame_idx: e.target.value })}
                    className="apple-input font-mono-num !text-[12px] !py-1"
                  />
                </div>
                <div>
                  <label className="text-[11px] block mb-0.5" style={{ color: "var(--text-secondary)" }}>
                    强度 ({img.strength.toFixed(2)})
                  </label>
                  <input
                    type="number"
                    min={0}
                    max={2}
                    step={0.05}
                    value={img.strength}
                    onChange={(e) => updateItem(i, { strength: Number(e.target.value) })}
                    className="apple-input font-mono-num !text-[12px] !py-1"
                  />
                </div>
                <div>
                  <label className="text-[11px] block mb-0.5" style={{ color: "var(--text-secondary)" }}>
                    绑定方式
                  </label>
                  <select
                    value={img.binding}
                    onChange={(e) => updateItem(i, { binding: e.target.value as ImageAnchor["binding"] })}
                    className="apple-input !text-[12px] !py-1"
                  >
                    <option value="auto">auto (自动)</option>
                    <option value="guide">guide (软引导)</option>
                    <option value="replace">replace (强替换)</option>
                  </select>
                </div>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
