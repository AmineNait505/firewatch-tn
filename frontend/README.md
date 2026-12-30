# Frontend FireWatch TN

React + Vite + TailwindCSS. Le navigateur appelle `/api/...`, que Vite (développement) ou nginx
(Docker) redirige vers FastAPI.

```bash
dvc pull frontend/public/examples.dvc   # images de la galerie (depuis la racine du dépôt)
npm install
npm run dev      # http://localhost:5173, avec l'API lancée sur le port 8000
npm run lint && npm test
```

| Fichier | Rôle |
|---|---|
| `src/App.jsx` | État de la page : image, webcam, seuil, résultat |
| `src/services/api.js` | Appels à l'API et mesure de la latence côté client |
| `src/components/Dropzone.jsx`, `FilePicker.jsx` | Glisser-déposer et choix d'un fichier |
| `src/components/Gallery.jsx` | Images d'exemple (test D-Fire) analysées en 1 clic |
| `src/components/Webcam.jsx` | Inférence continue sur la webcam |
| `src/components/BoundingBoxCanvas.jsx` | Image et boîtes dessinées par classe |
| `src/components/ResultPanel.jsx` | Verdict, barres de confiance, latences |
