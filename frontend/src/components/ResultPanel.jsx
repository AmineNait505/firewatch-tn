import { classInfo, formatMs, formatPercent, verdict } from "../lib/detections.js";

function ConfidenceBar({ detection }) {
  const { label, color } = classInfo(detection.class_name);
  return (
    <li>
      <div className="flex justify-between">
        <span>{label}</span>
        <span className="tabular-nums">{formatPercent(detection.confidence)}</span>
      </div>
      <div className="mt-1 h-2 overflow-hidden rounded-full bg-pine">
        <div
          className="h-full origin-left rounded-full transition-[width] duration-500 ease-out starting:w-0!"
          style={{ width: `${detection.confidence * 100}%`, backgroundColor: color }}
        />
      </div>
    </li>
  );
}

function Latency({ label, value, hint }) {
  return (
    <div className="flex items-baseline justify-between gap-3 py-1.5">
      <dt>
        {label} <span className="block text-sm text-lichen">{hint}</span>
      </dt>
      <dd className="font-display text-2xl whitespace-nowrap tabular-nums">{formatMs(value)}</dd>
    </div>
  );
}

export default function ResultPanel({ result, busy }) {
  const detections = result?.detections ?? [];
  const alert = detections.length > 0;
  let tone = "border-line";
  if (result) tone = alert ? "border-fire bg-fire/15" : "border-clear bg-clear/10";

  return (
    <div className="space-y-5">
      <div role="status" className={`rounded-lg border-2 p-4 ${tone}`}>
        <p className="font-display text-3xl leading-tight">
          {result ? verdict(detections) : busy ? "Analyse en cours…" : "En attente d'une image"}
        </p>
        <p className="mt-1 text-lichen">
          {alert
            ? "À confirmer par l'opérateur avant toute intervention."
            : result
              ? "Aucune détection au-dessus du seuil d'alerte."
              : "Le résultat s'affichera ici."}
        </p>
      </div>

      {alert && (
        <section>
          <h2 className="mb-2 font-semibold">
            {detections.length} détection{detections.length > 1 ? "s" : ""}, par confiance
          </h2>
          <ul className="max-h-60 space-y-3 overflow-y-auto pr-1">
            {detections.map((d, i) => (
              <ConfidenceBar key={i} detection={d} />
            ))}
          </ul>
        </section>
      )}

      <section>
        <h2 className="font-semibold">Latence</h2>
        <dl className="divide-y divide-line">
          <Latency label="Client" hint="Aller-retour vu par le navigateur" value={result?.client_ms} />
          <Latency label="Serveur" hint="Décodage, modèle et tri des boîtes" value={result?.total_ms} />
          <Latency label="Modèle seul" hint="Calcul ONNX Runtime" value={result?.inference_ms} />
        </dl>
      </section>
    </div>
  );
}
