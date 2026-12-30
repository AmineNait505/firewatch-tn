import { useState } from "react";

// D-Fire TEST images (never seen in training). `truth` comes from the dataset labels.
const EXAMPLES = [
  { file: "AoF08370.jpg", title: "Colline, caméra fixe", truth: "Fumée" },
  { file: "AoF06958.jpg", title: "Même caméra, autre jour", truth: "Rien" },
  { file: "AoF07976.jpg", title: "Crête dans la brume", truth: "Fumée" },
  { file: "PublicDataset01323.jpg", title: "Pins en feu", truth: "Fumée et flammes" },
  { file: "WEB10777.jpg", title: "Feu de broussailles", truth: "Fumée et flammes" },
  { file: "AoF07752.jpg", title: "Départ de feu, nuit", truth: "Fumée et flammes" },
  { file: "WEB09793.jpg", title: "Forêt, ciel blanc", truth: "Rien" },
  { file: "WEB10081.jpg", title: "Ciel nuageux", truth: "Rien" },
];

export default function Gallery({ onFile, selected }) {
  const [missing, setMissing] = useState([]);
  const examples = EXAMPLES.filter((e) => !missing.includes(e.file));
  if (!examples.length) return null;

  async function choose(file) {
    const response = await fetch(`/examples/${file}`);
    onFile(new File([await response.blob()], file, { type: "image/jpeg" }));
  }

  return (
    <section aria-labelledby="gallery-title">
      <h2 id="gallery-title" className="mb-2 font-semibold">
        Images d'exemple
      </h2>
      <ul className="grid grid-cols-2 gap-3 sm:grid-cols-4 xl:grid-cols-8">
        {examples.map(({ file, title, truth }) => (
          <li key={file}>
            <button
              type="button"
              onClick={() => choose(file)}
              aria-pressed={selected === file}
              className="group block w-full cursor-pointer text-left"
            >
              <img
                src={`/examples/${file}`}
                alt=""
                onError={() => setMissing((m) => [...m, file])}
                className={`aspect-video w-full rounded object-cover ring-2 transition ${
                  selected === file ? "ring-mist" : "ring-transparent group-hover:ring-line"
                }`}
              />
              <span className="mt-1.5 block text-sm leading-tight">{title}</span>
              <span className="block text-sm text-lichen">Réalité : {truth}</span>
            </button>
          </li>
        ))}
      </ul>
    </section>
  );
}
