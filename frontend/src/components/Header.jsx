export default function Header({ health, metadata }) {
  let status = { text: "Connexion à l'API…", color: "bg-lichen" };
  if (health === "offline") status = { text: "API injoignable", color: "bg-fire" };
  else if (health && !health.model_loaded) status = { text: "Modèle non chargé", color: "bg-fire" };
  else if (health) status = { text: "API en ligne", color: "bg-clear" };

  return (
    <header className="flex flex-wrap items-end justify-between gap-x-8 gap-y-3 border-b border-line pb-4">
      <div>
        <h1 className="font-display text-4xl leading-none">FireWatch TN</h1>
        <p className="mt-1.5 text-lichen">Détection précoce des feux de forêt sur images de caméras</p>
      </div>
      <div className="text-sm sm:text-right">
        <p className="flex items-center gap-2 sm:justify-end">
          <span aria-hidden="true" className={`size-2.5 rounded-full ${status.color}`} />
          {status.text}
        </p>
        {metadata && (
          <p className="mt-1 text-lichen">
            {metadata.architecture}, {metadata.input_size} px, version {metadata.version}
            {metadata.metrics.mAP50 != null &&
              `, mAP50 test ${metadata.metrics.mAP50.toFixed(2).replace(".", ",")}`}
          </p>
        )}
      </div>
    </header>
  );
}
