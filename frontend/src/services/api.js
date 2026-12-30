// Calls to the FastAPI backend.
const BASE = "/api";

export class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.status = status;
  }
}

async function request(path, options) {
  let response;
  try {
    response = await fetch(`${BASE}${path}`, options);
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw new ApiError("API injoignable. Vérifiez que le serveur est démarré.", 0);
  }
  if (response.ok) return response;
  if (response.status === 503) {
    throw new ApiError("Le modèle n'est pas chargé sur le serveur.", 503);
  }
  if (response.status === 400) {
    throw new ApiError("Fichier refusé : envoyez une image valide de moins de 10 Mo.", 400);
  }
  if (response.status === 413) throw new ApiError("Image trop lourde (10 Mo maximum).", 413);
  if (response.status >= 500) {
    throw new ApiError("API injoignable. Vérifiez que le serveur est démarré.", response.status);
  }
  throw new ApiError(`Erreur inattendue du serveur (${response.status}).`, response.status);
}

export const getHealth = async (signal) => (await request("/health", { signal })).json();
export const getMetadata = async (signal) => (await request("/model/metadata", { signal })).json();

function imageRequest(path, blob, conf, signal) {
  const body = new FormData();
  body.append("file", blob, blob.name ?? "image.jpg");
  const query = conf == null ? "" : `?conf=${conf}`;
  return request(`${path}${query}`, { method: "POST", body, signal });
}

/** Prediction + time seen by the user (network + server), in ms. */
export async function predict(blob, conf, signal) {
  const start = performance.now();
  const response = await imageRequest("/predict", blob, conf, signal);
  const result = await response.json();
  return { ...result, client_ms: performance.now() - start };
}

/** Annotated PNG drawn by the server. */
export async function getAnnotatedImage(blob, conf) {
  return (await imageRequest("/predict/visualize", blob, conf)).blob();
}
