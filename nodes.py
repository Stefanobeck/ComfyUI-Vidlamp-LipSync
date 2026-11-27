"""ComfyUI nodes of Vidlamp Lip Sync: a video with a person + any audio -> the same video with the mouth saying
that audio. Only the mouth area changes; the rest of every frame is the original pixel."""
import os

import numpy as np
import torch

import comfy.model_management as mm
import comfy.utils
import folder_paths

from .engine import VERSIONS, LipSyncEngine, SAMPLE_RATE

_CACHE = {}     # one engine kept ready between runs: {"key": ..., "engine": ...}


def _model_dir(folder_name: str) -> str:
    """models/latentsync/<name> first, then the place other LatentSync nodes use (models/checkpoints/<name>)."""
    cercati = [os.path.join(folder_paths.models_dir, "latentsync", folder_name)]
    cercati += [os.path.join(d, folder_name) for d in folder_paths.get_folder_paths("checkpoints")]
    for c in cercati:
        if os.path.isdir(c):
            return c
    raise FileNotFoundError(
        f"{folder_name} not found. Put the model folder (latentsync_unet.pt, whisper/tiny.pt, vae/) in:\n  "
        + cercati[0])


def _face_task() -> str:
    return os.path.join(folder_paths.models_dir, "mediapipe", "face_landmarker.task")


class VidlampLipSyncLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": (list(VERSIONS), {"tooltip": "1.6 is sharper and needs a 12 GB video card. 1.5 is for 8 GB cards."}),
        }}

    RETURN_TYPES = ("LIPSYNC_MODEL",)
    RETURN_NAMES = ("lipsync_model",)
    FUNCTION = "load"
    CATEGORY = "Vidlamp/Lip Sync"

    def load(self, model):
        folder_name, config = VERSIONS[model]
        ckpt_dir = _model_dir(folder_name)
        chiave = (ckpt_dir, config)
        if _CACHE.get("key") != chiave:
            vecchio = _CACHE.pop("engine", None)
            if vecchio is not None:
                vecchio.to_cpu()
                del vecchio
            _CACHE.clear()
            _CACHE["engine"] = LipSyncEngine(ckpt_dir, config, _face_task(), device=mm.get_torch_device())
            _CACHE["key"] = chiave
        return (_CACHE["engine"],)


class VidlampLipSync:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "lipsync_model": ("LIPSYNC_MODEL",),
            "images": ("IMAGE", {"tooltip": "The video frames: one person, face visible."}),
            "audio": ("AUDIO", {"tooltip": "The speech the mouth must follow. It becomes the audio of the result."}),
            "fps": ("FLOAT", {"default": 25.0, "min": 1.0, "max": 120.0, "step": 0.001,
                              "tooltip": "Frames per second of the video (connect it from the video's own value)."}),
            "lip_strength": ("FLOAT", {"default": 1.5, "min": 1.0, "max": 3.0, "step": 0.1,
                                       "tooltip": "Higher = wider, more marked mouth movements."}),
            "steps": ("INT", {"default": 8, "min": 4, "max": 50,
                              "tooltip": "8 is enough (tested: same mouth as 20, half the time)."}),
            "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFF}),
            "area": (["mouth and jaw", "lower face"], {
                "tooltip": "mouth and jaw: only inside the outline of the face. lower face: the whole area the model "
                           "redraws (from the middle of the nose down), for beards or faces the outline misses."}),
            "sharpen": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                  "tooltip": "Extra sharpness on the new mouth only."}),
            "length": (["audio", "video"], {
                "tooltip": "audio: the result lasts as long as the speech (a shorter video plays forward and back). "
                           "video: the result lasts as long as the video (the speech is cut or followed by silence)."}),
            "keep_model_loaded": ("BOOLEAN", {"default": False,
                                              "tooltip": "On: the next run starts faster, but the video memory stays used."}),
        }}

    DESCRIPTION = ("The face is found with MediaPipe Face Landmarker (models/mediapipe/face_landmarker.task, runs on "
                   "the CPU). The mouth is redrawn by LatentSync in the lower part of the aligned face crop. "
                   "Connect paste_data to 'show the face found' to see it.")
    RETURN_TYPES = ("IMAGE", "AUDIO", "IMAGE", "LIPSYNC_PASTE")
    RETURN_NAMES = ("images", "audio", "faces", "paste_data")
    FUNCTION = "sync"
    CATEGORY = "Vidlamp/Lip Sync"

    def sync(self, lipsync_model, images, audio, fps, lip_strength, steps, seed, area, sharpen, length,
             keep_model_loaded):
        wave = audio["waveform"]                      # batch x channels x samples
        sr = int(audio["sample_rate"])
        mono = wave[0].mean(dim=0)
        if sr != SAMPLE_RATE:
            import torchaudio
            mono = torchaudio.functional.resample(mono, sr, SAMPLE_RATE)

        # the other models ComfyUI holds leave the video card before this one enters
        mm.unload_all_models()
        mm.soft_empty_cache()

        barra = {}

        def avanza(fatto, totale, disegna=None):
            mm.throw_exception_if_processing_interrupted()
            if "b" not in barra:
                barra["b"] = comfy.utils.ProgressBar(totale)
            # (27/11/2026) nell'anteprima dal vivo: il fotogramma con la zona che si rifa' in rosso
            if disegna is not None:
                try:
                    from PIL import Image
                    img = (disegna().clamp(0, 1) * 255).round().to(torch.uint8).numpy()
                    h, w = img.shape[:2]
                    piccola = Image.fromarray(img).resize((448, max(2, round(h * 448 / w))))
                    barra["b"].update_absolute(fatto, totale, ("JPEG", piccola, 448))
                    return
                except Exception:  # noqa: BLE001 - l'anteprima non deve mai fermare il lavoro
                    pass
            barra["b"].update_absolute(fatto, totale)

        try:
            out, facce, senza, incolla = lipsync_model.run(images.cpu().float(), mono.cpu().numpy().astype(np.float32),
                                                  fps=float(fps), steps=int(steps), lip_strength=float(lip_strength),
                                                  seed=int(seed), area=area, sharpen=float(sharpen), length=length,
                                                  progress=avanza)
        finally:
            if not keep_model_loaded:
                lipsync_model.to_cpu()
                mm.soft_empty_cache()
        if senza:
            print(f"[Vidlamp Lip Sync] {senza} frames without a visible face were left as they are.")

        # the audio that goes with the result: the speech given, as long as the frames
        campioni = int(round(len(out) / float(fps) * sr))
        w = wave[:1, :, :campioni]
        if w.shape[-1] < campioni:
            w = torch.nn.functional.pad(w, (0, campioni - w.shape[-1]))
        return (out, {"waveform": w, "sample_rate": sr}, facce, incolla)


class VidlampLipSyncPaste:
    """After an enhancer worked on the `faces` of the Lip Sync node: puts them back into the original video, mouth
    area only. Everything else in the frames stays the original pixel."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "lipsync_model": ("LIPSYNC_MODEL",),
            "images": ("IMAGE", {"tooltip": "The ORIGINAL video frames, the same given to Lip Sync."}),
            "faces": ("IMAGE", {"tooltip": "The faces from Lip Sync after the enhancer (any size, same number and order)."}),
            "paste_data": ("LIPSYNC_PASTE",),
            "area": (["mouth and jaw", "lower face"],),
        }}

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "paste"
    CATEGORY = "Vidlamp/Lip Sync"

    def paste(self, lipsync_model, images, faces, paste_data, area):
        return (lipsync_model.paste(images.cpu().float(), faces.cpu().float(), paste_data, area),)


class VidlampLipSyncFaceCheck:
    """Shows what the Lip Sync node found: the face (found with MediaPipe Face Landmarker), the points it is aligned
    on and the area of the frame that gets replaced."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "lipsync_model": ("LIPSYNC_MODEL",),
            "images": ("IMAGE", {"tooltip": "The ORIGINAL video frames, the same given to Lip Sync."}),
            "paste_data": ("LIPSYNC_PASTE",),
            "area": (["mouth and jaw", "lower face"],),
            "every": ("INT", {"default": 1, "min": 1, "max": 100,
                              "tooltip": "1 = all the frames; 5 = one frame every 5 (lighter)."}),
        }}

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("face_check",)
    FUNCTION = "check"
    CATEGORY = "Vidlamp/Lip Sync"
    DESCRIPTION = ("Red: the area that is replaced. Green: the outline of the face found by MediaPipe Face Landmarker "
                   "(models/mediapipe/face_landmarker.task). Yellow: the three points the face is aligned on.")

    def check(self, lipsync_model, images, paste_data, area, every):
        return (lipsync_model.preview(images.cpu().float(), paste_data, area, every),)


NODE_CLASS_MAPPINGS = {
    "VidlampLipSyncLoader": VidlampLipSyncLoader,
    "VidlampLipSync": VidlampLipSync,
    "VidlampLipSyncPaste": VidlampLipSyncPaste,
    "VidlampLipSyncFaceCheck": VidlampLipSyncFaceCheck,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "VidlampLipSyncLoader": "Load Lip Sync Model (Vidlamp)",
    "VidlampLipSync": "Lip Sync: make the video say this audio (Vidlamp)",
    "VidlampLipSyncPaste": "Lip Sync: put enhanced faces back, mouth only (Vidlamp)",
    "VidlampLipSyncFaceCheck": "Lip Sync: show the face found and the replaced area (Vidlamp)",
}
