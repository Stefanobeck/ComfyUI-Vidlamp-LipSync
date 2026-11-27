"""Vidlamp Face Fix nodes: find the face in every frame of a video, cut it as an aligned crop that an enhancer
(SeedVR2 or any other) can work on, then put the enhanced faces back. Only the face changes: every other pixel of
the frames stays the original one. No lip sync model is loaded: the face is found with MediaPipe on the CPU."""
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import comfy.model_management as mm
import comfy.utils
import folder_paths

from .engine import _blur

BLOCK = 16
PREVIEW_W = 448            # width of the small picture sent to the preview while the node works


def _show(bar, done, total, rgb, ovale=None):
    """Sends a small picture to ComfyUI's live preview: the frame, with the face area in red when given."""
    from PIL import Image

    h, w = rgb.shape[:2]
    s = PREVIEW_W / w
    piccola = cv2.resize(rgb, (PREVIEW_W, max(2, int(round(h * s)))), interpolation=cv2.INTER_AREA)
    if ovale is not None:
        punti = np.round(ovale * s).astype(np.int32)
        velo = piccola.copy()
        cv2.fillPoly(velo, [punti], (255, 40, 40))
        piccola = cv2.addWeighted(velo, 0.45, piccola, 0.55, 0)
        cv2.polylines(piccola, [punti], True, (60, 220, 90), 1, cv2.LINE_AA)
    bar.update_absolute(done, total, ("JPEG", Image.fromarray(piccola), PREVIEW_W))


def _find_and_crop(frames: torch.Tensor, res: int, margin: float):
    """Finds the face in every frame (MediaPipe, CPU) and cuts a square crop around its whole outline (forehead to
    chin, with `margin` of room), not deformed. The position is smoothed over time so the crop does not shake.
    Returns (crops n x res x res x 3 float, paste data)."""
    from .face import FaceFinder

    n, H, W, _ = frames.shape
    finder = FaceFinder(os.path.join(folder_paths.models_dir, "mediapipe", "face_landmarker.task"))
    try:
        def rgb_di(i):
            return (frames[i].clamp(0, 1) * 255).round().to(torch.uint8).numpy()

        trovati = []
        barra = comfy.utils.ProgressBar(n)
        for i in range(n):
            mm.throw_exception_if_processing_interrupted()
            rgb = rgb_di(i)
            trovati.append(finder(rgb))
            # the face as it is tracked, frame after frame, in the live preview
            _show(barra, i + 1, n, rgb, trovati[-1][1] if trovati[-1] is not None else None)
    finally:
        finder.close()
    con_volto = [i for i in range(n) if trovati[i] is not None]
    if not con_volto:
        raise RuntimeError("No face found in the video: the person's face must be visible.")
    senza = set(range(n)) - set(con_volto)
    ovali, quadri = [], []
    for i in range(n):
        j = i if trovati[i] is not None else min(con_volto, key=lambda k: abs(k - i))
        ovale = trovati[j][1]
        ovali.append(ovale)
        c = (ovale.min(axis=0) + ovale.max(axis=0)) / 2
        quadri.append([c[0], c[1], float(max(np.ptp(ovale[:, 0]), np.ptp(ovale[:, 1]))) * float(margin)])
    quadri = np.array(quadri, dtype=np.float64)
    # moving average over 5 frames: a steady crop, the face moves inside it
    liscio = quadri.copy()
    for i in range(n):
        a, b = max(0, i - 2), min(n, i + 3)
        liscio[i] = quadri[a:b].mean(axis=0)
    crops, matrici = [], []
    for i in range(n):
        cx, cy, lato = liscio[i]
        s = res / lato
        M = np.array([[s, 0.0, res / 2 - s * cx], [0.0, s, res / 2 - s * cy]], dtype=np.float64)
        crop = cv2.warpAffine(rgb_di(i), M, (res, res), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LANCZOS4,
                              borderMode=cv2.BORDER_REPLICATE)
        crops.append(torch.from_numpy(crop))
        matrici.append(torch.from_numpy(M).float().unsqueeze(0))
    incolla = {"matrici": matrici, "ovali": ovali, "senza": senza, "indici": list(range(n)), "fh": res, "fw": res,
               "res": res, "H": H, "W": W}
    return torch.stack(crops).float() / 255.0, incolla


def _whole_face(ovale: np.ndarray, H: int, W: int, grow: float) -> torch.Tensor:
    """1 x H x W mask of the face outline, made `grow` times wider around its centre, with a soft edge."""
    c = ovale.mean(axis=0)
    p = (ovale - c) * float(grow) + c
    m = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(m, [np.round(p).astype(np.int32)], 255)
    k = max(3, int(np.ptp(ovale[:, 0]) * 0.12) | 1)
    m = cv2.GaussianBlur(m, (k, k), 0)
    return torch.from_numpy(m).float().div(255.0).unsqueeze(0)


class VidlampFaceCrop:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE", {"tooltip": "The video frames. With more faces in a frame, the largest one is used."}),
            "size": ("INT", {"default": 512, "min": 256, "max": 1024, "step": 64,
                             "tooltip": "Side of the square face crops."}),
            "margin": ("FLOAT", {"default": 1.35, "min": 1.0, "max": 2.0, "step": 0.05,
                                 "tooltip": "Room around the face in the crop: 1 = tight on the outline."}),
        }}

    RETURN_TYPES = ("IMAGE", "FACE_PASTE")
    RETURN_NAMES = ("faces", "paste_data")
    FUNCTION = "crop"
    CATEGORY = "Vidlamp/Face Fix"
    DESCRIPTION = ("Finds the face in every frame (MediaPipe Face Landmarker, on the CPU) and cuts an square crop "
                   "around it. Send the crops to an enhancer, then to 'Face Fix: put the faces back'.")

    def crop(self, images, size, margin):
        facce, incolla = _find_and_crop(images.cpu().float(), int(size), float(margin))
        if incolla["senza"]:
            print(f"[Vidlamp Face Fix] {len(incolla['senza'])} frames without a visible face will be left as they are.")
        return (facce, incolla)


class VidlampFacePaste:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE", {"tooltip": "The ORIGINAL video frames, the same given to the crop node."}),
            "faces": ("IMAGE", {"tooltip": "The face crops after the enhancer (any size, same number and order)."}),
            "paste_data": ("FACE_PASTE",),
            "grow": ("FLOAT", {"default": 1.0, "min": 0.8, "max": 1.4, "step": 0.02,
                               "tooltip": "1 = the outline of the face. Higher = a wider area (edge of hair, ears)."}),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                   "tooltip": "1 = the enhanced face. Lower = mixed with the original face."}),
        }}

    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("images", "face_check")
    FUNCTION = "paste"
    CATEGORY = "Vidlamp/Face Fix"
    DESCRIPTION = ("Puts the enhanced faces back into the original frames, inside the outline of the face only. "
                   "face_check shows in red the area that was replaced.")

    @torch.no_grad()
    def paste(self, images, faces, paste_data, grow, strength):
        import kornia

        incolla = paste_data
        frames = images.cpu().float()
        n = len(incolla["indici"])
        if faces.shape[0] != n:
            raise RuntimeError(f"The faces are {faces.shape[0]} but the crop node made {n}: connect all of them, in order.")
        if frames.shape[1] != incolla["H"] or frames.shape[2] != incolla["W"]:
            raise RuntimeError("These are not the frames the faces were cut from (different size).")
        dev = mm.get_torch_device()
        fh, fw, H, W = incolla["fh"], incolla["fw"], incolla["H"], incolla["W"]
        out = frames.clone()
        controllo = frames.clone()
        # the crop itself, with a soft border: nothing is pasted outside what the enhancer has seen
        bordo = torch.zeros((1, 1, fh, fw), device=dev)
        m = max(2, int(min(fh, fw) * 0.06))
        bordo[:, :, m:-m, m:-m] = 1.0
        bordo = _blur(bordo, m | 1)
        rosso = torch.tensor([1.0, 0.1, 0.1])
        barra = comfy.utils.ProgressBar(n)
        for a in range(0, n, BLOCK):
            mm.throw_exception_if_processing_interrupted()
            blocco = faces[a:a + BLOCK].to(dev).permute(0, 3, 1, 2).float()
            for j in range(blocco.shape[0]):
                kk = a + j
                if kk in incolla["senza"]:
                    controllo[kk] = controllo[kk] * 0.5
                    continue
                inv = kornia.geometry.transform.invert_affine_transform(incolla["matrici"][kk].to(dev))
                viso = F.interpolate(blocco[j:j + 1], size=(fh, fw), mode="bicubic", align_corners=False, antialias=True)
                viso = kornia.geometry.transform.warp_affine(viso, inv, (H, W), mode="bicubic", padding_mode="zeros")
                alpha = kornia.geometry.transform.warp_affine(bordo, inv, (H, W), mode="bilinear",
                                                              padding_mode="zeros")[0]
                alpha = alpha * _whole_face(incolla["ovali"][kk], H, W, grow).to(dev) * float(strength)
                orig = out[kk].to(dev).permute(2, 0, 1)
                out[kk] = (orig + alpha * (viso[0].clamp(0, 1) - orig)).permute(1, 2, 0).cpu()
                ac = alpha.cpu().permute(1, 2, 0) * 0.55
                controllo[kk] = controllo[kk] * (1 - ac) + rosso * ac
                if kk % 2 == 0 or kk == n - 1:           # the frame with its new face, in the live preview
                    _show(barra, kk + 1, n, (out[kk].clamp(0, 1) * 255).round().to(torch.uint8).numpy())
        return (out, controllo)


NODE_CLASS_MAPPINGS = {
    "VidlampFaceCrop": VidlampFaceCrop,
    "VidlampFacePaste": VidlampFacePaste,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "VidlampFaceCrop": "Face Fix: find and crop the face (Vidlamp)",
    "VidlampFacePaste": "Face Fix: put the faces back (Vidlamp)",
}
