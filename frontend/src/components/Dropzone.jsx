import { useState } from "react";

/** Drop area around the stage. */
export default function Dropzone({ onFile, children }) {
  const [dragging, setDragging] = useState(false);

  function drop(event) {
    event.preventDefault();
    setDragging(false);
    const file = event.dataTransfer.files[0];
    if (file) onFile(file);
  }

  return (
    <div
      onDragOver={(event) => {
        event.preventDefault();
        setDragging(true);
      }}
      onDragLeave={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget)) setDragging(false);
      }}
      onDrop={drop}
      className={`relative grid h-full place-items-center overflow-hidden rounded-lg border bg-black/30 ${
        dragging ? "border-smoke" : "border-line"
      }`}
    >
      {children}
      {dragging && (
        <div className="pointer-events-none absolute inset-0 grid place-items-center bg-pine/85 text-xl font-semibold">
          Déposez l'image pour l'analyser
        </div>
      )}
    </div>
  );
}
