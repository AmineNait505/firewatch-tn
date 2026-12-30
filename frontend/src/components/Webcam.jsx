import { useEffect, useEffectEvent, useRef, useState } from "react";
import { predict } from "../services/api.js";
import BoundingBoxCanvas from "./BoundingBoxCanvas.jsx";

const ERRORS = {
  NotAllowedError: "Accès à la caméra refusé. Autorisez-la dans le navigateur, puis réessayez.",
  NotFoundError: "Aucune caméra trouvée sur cet appareil.",
  NotReadableError: "La caméra est déjà utilisée par une autre application.",
};

const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function grabFrame(video) {
  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);
  return canvas;
}

/** Continuous inference: a new frame is sent as soon as the previous answer arrives. */
export default function Webcam({ conf, onResult, onError }) {
  const video = useRef(null);
  const [frame, setFrame] = useState(null);

  const analyse = useEffectEvent(async (signal) => {
    const canvas = grabFrame(video.current);
    const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.85));
    const result = await predict(blob, conf, signal);
    if (signal.aborted) return;
    // The boxes are drawn on the very frame that was analysed, so they never lag behind.
    setFrame({ source: canvas, detections: result.detections });
    onResult(result);
  });
  const fail = useEffectEvent((message) => onError(message));

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    let stream;

    async function run() {
      if (!navigator.mediaDevices) {
        fail("La caméra exige une page en https ou sur localhost.");
        return;
      }
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 1280 }, facingMode: "environment" },
        });
        if (signal.aborted) {
          stream.getTracks().forEach((track) => track.stop());
          return;
        }
        video.current.srcObject = stream;
        await video.current.play();
      } catch (error) {
        if (!signal.aborted) fail(ERRORS[error.name] ?? "La caméra n'a pas pu démarrer.");
        return;
      }
      while (!signal.aborted) {
        if (video.current.videoWidth < 16) {
          await wait(50); // the camera has not delivered a real image yet
          continue;
        }
        try {
          await analyse(signal);
          await wait(30);
        } catch (error) {
          if (signal.aborted) return;
          fail(error.message);
          await wait(2000); // the API may be restarting: try again
        }
      }
    }

    run();
    return () => {
      controller.abort();
      stream?.getTracks().forEach((track) => track.stop());
    };
  }, []);

  return (
    <>
      {/* Transparent, not display:none: browsers may stop decoding a hidden video. */}
      <video ref={video} muted playsInline className="absolute size-px opacity-0" />
      {frame ? <BoundingBoxCanvas {...frame} /> : <p className="text-lichen">Démarrage de la caméra…</p>}
    </>
  );
}
