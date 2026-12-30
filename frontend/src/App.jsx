import { useEffect, useRef, useState } from "react";
import BoundingBoxCanvas from "./components/BoundingBoxCanvas.jsx";
import Dropzone from "./components/Dropzone.jsx";
import FilePicker from "./components/FilePicker.jsx";
import Gallery from "./components/Gallery.jsx";
import Header from "./components/Header.jsx";
import ResultPanel from "./components/ResultPanel.jsx";
import Webcam from "./components/Webcam.jsx";
import { getAnnotatedImage, getHealth, getMetadata, predict } from "./services/api.js";

const NO_DETECTIONS = [];
const button =
  "cursor-pointer rounded-md border border-line bg-panel px-4 py-2 font-medium transition hover:border-lichen disabled:cursor-not-allowed disabled:opacity-50";

/** Checks the API every 5 s, and reads the model card each time the model version changes. */
function useApiStatus() {
  const [health, setHealth] = useState(null);
  const [metadata, setMetadata] = useState(null);
  const version = health?.model_version;

  useEffect(() => {
    const controller = new AbortController();
    const check = () =>
      getHealth(controller.signal)
        .then(setHealth)
        .catch(() => !controller.signal.aborted && setHealth("offline"));
    check();
    const timer = setInterval(check, 5000);
    return () => {
      controller.abort();
      clearInterval(timer);
    };
  }, []);

  useEffect(() => {
    if (!version) return;
    const controller = new AbortController();
    getMetadata(controller.signal)
      .then(setMetadata)
      .catch(() => {});
    return () => controller.abort();
  }, [version]);

  return { health, metadata };
}

export default function App() {
  const { health, metadata } = useApiStatus();
  const [webcam, setWebcam] = useState(false);
  const [image, setImage] = useState(null); // { file, bitmap }
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);
  const [chosenConf, setChosenConf] = useState(null); // null = threshold of the model
  const pending = useRef(null);
  const conf = chosenConf ?? metadata?.conf_threshold ?? 0.25;

  async function analyse(file, threshold) {
    pending.current?.abort(); // only the latest request counts
    const controller = new AbortController();
    pending.current = controller;
    setBusy(true);
    setError(null);
    try {
      const prediction = await predict(file, threshold, controller.signal);
      if (!controller.signal.aborted) setResult(prediction);
    } catch (failure) {
      if (!controller.signal.aborted) {
        setResult(null);
        setError(failure.message);
      }
    } finally {
      if (pending.current === controller) setBusy(false);
    }
  }

  async function openFile(file) {
    setWebcam(false);
    setResult(null);
    let bitmap;
    try {
      bitmap = await createImageBitmap(file);
    } catch {
      pending.current?.abort();
      setBusy(false);
      setImage(null);
      setError("Ce fichier n'est pas une image lisible.");
      return;
    }
    setImage({ file, bitmap });
    analyse(file, chosenConf);
  }

  function toggleWebcam() {
    pending.current?.abort();
    setBusy(false);
    setResult(null);
    setError(null);
    setImage(null);
    setWebcam(!webcam);
  }

  async function download() {
    try {
      const url = URL.createObjectURL(await getAnnotatedImage(image.file, chosenConf));
      const link = document.createElement("a");
      link.href = url;
      link.download = `firewatch-${image.file.name.replace(/\.\w+$/, "")}.png`;
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (failure) {
      setError(failure.message);
    }
  }

  return (
    <div className="mx-auto max-w-[1500px] space-y-6 px-4 py-6 sm:px-8">
      <Header health={health} metadata={metadata} />

      <main className="space-y-6">
        <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_21rem]">
          <div className="space-y-3">
            <div className="h-[45vh] min-h-72 lg:h-[56vh]">
              <Dropzone onFile={openFile}>
                {webcam && (
                  <Webcam
                    conf={chosenConf}
                    onError={setError}
                    onResult={(r) => {
                      setResult(r);
                      setError(null);
                    }}
                  />
                )}
                {!webcam && image && (
                  <BoundingBoxCanvas
                    source={image.bitmap}
                    detections={result?.detections ?? NO_DETECTIONS}
                  />
                )}
                {!webcam && !image && (
                  <div className="p-6 text-center">
                    <p className="text-xl font-semibold">Glissez une image ici</p>
                    <p className="mt-1 mb-4 text-lichen">
                      ou choisissez un fichier, un exemple ou la webcam
                    </p>
                    <FilePicker className={button} onFile={openFile}>
                      Choisir une image
                    </FilePicker>
                  </div>
                )}
              </Dropzone>
            </div>

            {error && (
              <p role="alert" className="rounded-md border border-fire bg-fire/15 px-4 py-2">
                {error}
              </p>
            )}

            <div className="flex flex-wrap items-center gap-3">
              <FilePicker className={button} onFile={openFile}>
                Ouvrir une image
              </FilePicker>
              <button type="button" className={button} onClick={toggleWebcam}>
                {webcam ? "Arrêter la webcam" : "Démarrer la webcam"}
              </button>
              <button type="button" className={button} onClick={download} disabled={!image || !result}>
                Télécharger l'image annotée
              </button>
              <label className="ml-auto flex items-center gap-3">
                Seuil d'alerte
                <input
                  type="range"
                  min="0.05"
                  max="0.95"
                  step="0.01"
                  value={conf}
                  className="w-36 accent-fire"
                  onChange={(event) => {
                    const value = Number(event.target.value);
                    setChosenConf(value);
                    if (image && !webcam) analyse(image.file, value);
                  }}
                />
                <span className="w-9 tabular-nums">{conf.toFixed(2).replace(".", ",")}</span>
              </label>
            </div>
          </div>

          <aside className="rounded-lg border border-line bg-panel p-4">
            <ResultPanel result={result} busy={busy || webcam} />
          </aside>
        </div>

        <Gallery onFile={openFile} selected={!webcam ? image?.file.name : null} />
      </main>
    </div>
  );
}
