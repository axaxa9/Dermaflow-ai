"use client";

import { useEffect, useRef, useState } from "react";
import { ChevronDown, ImagePlus, Loader2, Send, Square, X } from "lucide-react";
import { api } from "@/lib/api";

type Props = {
  busy: boolean;
  onSend: (text: string, imageId: string | null, condition: string | null) => void;
  onStop: () => void;
};

const pretty = (c: string) => c.replace(/_/g, " ");

export function Composer({ busy, onSend, onStop }: Props) {
  const [text, setText] = useState("");
  const [condition, setCondition] = useState("");
  const [conditions, setConditions] = useState<string[]>([]);
  const [preview, setPreview] = useState<string | null>(null);
  const [imageId, setImageId] = useState<string | null>(null);
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);
  const taRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    api.meta().then((m) => setConditions(m.conditions)).catch(() => {});
  }, []);

  useEffect(() => {
    const ta = taRef.current;
    if (!ta) return;
    ta.style.height = "auto";
    ta.style.height = Math.min(ta.scrollHeight, 200) + "px";
  }, [text]);

  async function pick(file: File | undefined) {
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      setUploadError("Please choose an image file.");
      return;
    }
    setUploadError(null);
    setPreview(URL.createObjectURL(file));
    setUploading(true);
    setImageId(null);
    try {
      setImageId((await api.upload(file)).image_id);
    } catch (e) {
      setUploadError((e as Error).message);
      setPreview(null);
    } finally {
      setUploading(false);
    }
  }

  function clearImage() {
    setPreview(null);
    setImageId(null);
    setUploadError(null);
    if (fileRef.current) fileRef.current.value = "";
  }

  const canSend = !busy && !uploading && (text.trim().length > 0 || !!imageId);

  function submit() {
    if (!canSend) return;
    onSend(text, imageId, condition || null);
    setText("");
    clearImage();
  }

  return (
    <div
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        pick(e.dataTransfer.files?.[0]);
      }}
      className={`glass rounded-3xl p-3 shadow-xl shadow-blush-200/40 transition ${dragging ? "ring-2 ring-blush-300" : ""}`}
    >
      {preview && (
        <div className="mb-2 flex items-center gap-3 px-2 pt-1">
          <div className="relative">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={preview} alt="Selected skin photo" className="h-16 w-16 rounded-xl object-cover" />
            {uploading && (
              <div className="absolute inset-0 grid place-items-center rounded-xl bg-black/60">
                <Loader2 className="h-5 w-5 animate-spin text-blush-500" />
              </div>
            )}
            <button
              onClick={clearImage}
              className="absolute -right-2 -top-2 rounded-full bg-blush-100 p-0.5 text-ink shadow"
              aria-label="Remove image"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
          <p className="text-xs text-muted">{uploading ? "Uploading…" : "Photo attached — add any details (where, how long, itchy?)"}</p>
        </div>
      )}
      {uploadError && <p className="px-3 pb-1 text-xs text-blush-700">{uploadError}</p>}

      <textarea
        ref={taRef}
        rows={1}
        value={text}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            submit();
          }
        }}
        placeholder="Write your query… e.g. “Can I use retinol with vitamin C?”"
        className="w-full resize-none bg-transparent px-3 py-2 text-[0.95rem] outline-none placeholder:text-muted/70"
      />

      <div className="mt-1 flex items-center gap-2 border-t border-blush-100 px-1 pt-2">
        <div className="relative">
          <select
            value={condition}
            onChange={(e) => setCondition(e.target.value)}
            className="appearance-none rounded-full border border-blush-200 bg-black/60 py-1.5 pl-3.5 pr-8 text-sm capitalize text-blush-600 outline-none transition hover:bg-blush-50"
            aria-label="Condition (optional)"
          >
            <option value="">Condition (optional)</option>
            {conditions.map((c) => (
              <option key={c} value={c}>
                {pretty(c)}
              </option>
            ))}
          </select>
          <ChevronDown className="pointer-events-none absolute right-2.5 top-1/2 h-4 w-4 -translate-y-1/2 text-blush-400" />
        </div>

        <button
          onClick={() => fileRef.current?.click()}
          className="flex items-center gap-1.5 rounded-full border border-blush-200 bg-black/60 px-3.5 py-1.5 text-sm text-blush-600 transition hover:bg-blush-50"
        >
          <ImagePlus className="h-4 w-4" />
          <span className="hidden sm:inline">Upload image</span>
        </button>
        <input
          ref={fileRef}
          type="file"
          accept="image/jpeg,image/png,image/webp"
          className="hidden"
          onChange={(e) => pick(e.target.files?.[0])}
        />

        <div className="flex-1" />
        {busy ? (
          <button
            onClick={onStop}
            className="grid h-10 w-10 place-items-center rounded-full bg-blush-100 text-blush-600 ring-1 ring-blush-400 transition hover:bg-blush-200"
            aria-label="Stop"
          >
            <Square className="h-4 w-4 fill-current" />
          </button>
        ) : (
          <button
            onClick={submit}
            disabled={!canSend}
            className="grid h-10 w-10 place-items-center rounded-full bg-gradient-to-br from-blush-500 to-blush-400 text-white shadow-[0_0_16px_rgba(255,20,147,0.7)] transition hover:scale-105 disabled:scale-100 disabled:opacity-40"
            aria-label="Send"
          >
            <Send className="h-4 w-4" />
          </button>
        )}
      </div>
    </div>
  );
}
