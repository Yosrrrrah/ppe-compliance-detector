import { useEffect, useRef, useState } from "react";

const ACCEPTED_TYPES = ["image/jpeg", "image/png", "image/webp"];
const ACCEPTED_EXTENSIONS = /\.(jpe?g|png|webp)$/i;
const MAX_FILE_BYTES = 10 * 1024 * 1024;

export default function Dropzone({ onFileSelect, onError }) {
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef(null);

  useEffect(() => {
    if (!file) {
      setPreviewUrl("");
      return undefined;
    }
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  function chooseFile(nextFile) {
    if (!nextFile) return;
    const validType =
      ACCEPTED_TYPES.includes(nextFile.type) || ACCEPTED_EXTENSIONS.test(nextFile.name);
    if (!validType) {
      onError("Choose a JPEG, PNG, or WebP image.");
      return;
    }
    if (nextFile.size > MAX_FILE_BYTES) {
      onError("Image must be 10 MB or smaller.");
      return;
    }
    setFile(nextFile);
    onError("");
    onFileSelect(nextFile);
  }

  function onDrop(event) {
    event.preventDefault();
    setDragging(false);
    chooseFile(event.dataTransfer.files[0]);
  }

  return (
    <div>
      <button
        className={`w-full rounded-2xl border border-dashed p-6 text-left transition ${
          dragging
            ? "border-mint bg-mint/10"
            : "border-slate-600 bg-slate-900/40 hover:border-slate-400"
        }`}
        onClick={() => inputRef.current?.click()}
        onDragEnter={(event) => {
          event.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDragOver={(event) => event.preventDefault()}
        onDrop={onDrop}
        type="button"
      >
        {previewUrl ? (
          <div className="flex items-center gap-4">
            <img
              alt="Selected image preview"
              className="h-20 w-24 rounded-xl object-cover"
              src={previewUrl}
            />
            <span className="min-w-0">
              <span className="block truncate font-medium text-white">{file.name}</span>
              <span className="mt-1 block text-sm text-slate-400">
                {(file.size / (1024 * 1024)).toFixed(2)} MB · Click to replace
              </span>
            </span>
          </div>
        ) : (
          <span className="flex flex-col items-center py-4 text-center">
            <span className="mb-3 grid h-12 w-12 place-items-center rounded-2xl bg-mint/10 text-xl text-mint">
              ↑
            </span>
            <span className="font-semibold text-white">Drop an image or browse files</span>
            <span className="mt-2 text-sm text-slate-400">JPEG, PNG, WebP · up to 10 MB</span>
          </span>
        )}
      </button>
      <input
        ref={inputRef}
        accept="image/jpeg,image/png,image/webp"
        className="sr-only"
        onChange={(event) => {
          chooseFile(event.target.files?.[0]);
          event.target.value = "";
        }}
        type="file"
      />
    </div>
  );
}
