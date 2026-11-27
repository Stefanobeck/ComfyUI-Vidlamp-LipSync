"""Finds the face with MediaPipe Face Landmarker (Apache 2.0, runs on the CPU) and returns the three points LatentSync
aligns on (centre of the two eyebrows, centre of the nose) plus the outline of the face.

The original LatentSync took those points from InsightFace "buffalo_l" (research-only weights). face_points.json holds
the weights that rebuild the same three points from MediaPipe's 478 landmarks (fitted on 63 faces, mean error 3-4%
of the distance between the eyebrows; all weights positive, so landmark jitter is averaged, not amplified)."""
import json
import os

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))

# MediaPipe face mesh: outline of the face, clockwise from the top of the forehead
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176,
             149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]


class FaceFinder:
    def __init__(self, task_path: str):
        import mediapipe as mp
        from mediapipe.tasks import python as mpp
        from mediapipe.tasks.python import vision

        if not os.path.isfile(task_path):
            raise FileNotFoundError(
                f"MediaPipe face model not found: {task_path}\n"
                "Download face_landmarker.task (3.7 MB) from "
                "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
            )
        self._mp = mp
        # the file is read here and passed as bytes: MediaPipe on Windows fails on paths with non-ASCII letters
        with open(task_path, "rb") as f:
            dati = f.read()
        self._landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=mpp.BaseOptions(model_asset_buffer=dati), num_faces=4))
        with open(os.path.join(_HERE, "face_points.json"), encoding="utf-8") as f:
            t = json.load(f)
        self._sx, self._dx = t["sopracciglio_sx"], t["sopracciglio_dx"]
        self._w_brow = np.array(t["pesi_sopracciglio"], dtype=np.float64)
        self._nose_c = t["naso_centro"]
        self._nose_pairs = [tuple(c) for c in t["naso_coppie"]]
        self._w_nose = np.array(t["pesi_naso"], dtype=np.float64)

    def __call__(self, rgb: np.ndarray):
        """rgb: H x W x 3 uint8. Returns (three points 3x2, face outline Nx2) in pixels, or None when there is no face.
        With more faces in the frame, the largest one."""
        h, w = rgb.shape[:2]
        r = self._landmarker.detect(self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                                                   data=np.ascontiguousarray(rgb)))
        if not r.face_landmarks:
            return None
        migliore, area_max = None, 0.0
        for volto in r.face_landmarks:
            p = np.array([[q.x * w, q.y * h] for q in volto], dtype=np.float64)
            ovale = p[FACE_OVAL]
            area = float(np.ptp(ovale[:, 0]) * np.ptp(ovale[:, 1]))
            if area > area_max:
                migliore, area_max = p, area
        p = migliore
        naso = p[self._nose_c].T @ self._w_nose[:len(self._nose_c)]
        for i, (a, b) in enumerate(self._nose_pairs):
            naso = naso + self._w_nose[len(self._nose_c) + i] * (p[a] + p[b]) / 2
        tre = np.array([p[self._sx].T @ self._w_brow, p[self._dx].T @ self._w_brow, naso])
        return tre, p[FACE_OVAL]

    def close(self):
        try:
            self._landmarker.close()
        except Exception:  # noqa: BLE001
            pass
