# Vidlamp Lip Sync (ComfyUI)

A video with a person + any audio -> the same video with the mouth saying that audio.

- **Only the mouth area changes.** Every other pixel of every frame is the original one: no loss of quality on the
  rest of the video.
- **No re-compression**: frames go in and out as ComfyUI images.
- **Nothing to install by hand**: no ffmpeg program needed.
- Face found with **MediaPipe** (Apache 2.0), on the CPU.
- Model: **LatentSync 1.6** (12 GB video cards) or **1.5** (8 GB).

## Nodes
- **Load Lip Sync Model (Vidlamp)**
- **Lip Sync: make the video say this audio (Vidlamp)**: `images` + `audio` -> `images`, `audio`, `faces`
  (the redrawn face crops, to check the result).
- **Face Fix: find and crop the face (Vidlamp)** and **Face Fix: put the faces back (Vidlamp)**: the face is
  found in every frame and cropped; any model can improve the crops (for example SeedVR2), then only the face,
  inside its outline, goes back into the original frames. The live preview shows the tracked face.

## Models
```
ComfyUI/models/latentsync/LatentSync-1.6/latentsync_unet.pt      (ByteDance/LatentSync-1.6)
ComfyUI/models/latentsync/LatentSync-1.6/whisper/tiny.pt
ComfyUI/models/latentsync/LatentSync-1.6/vae/config.json + diffusion_pytorch_model.safetensors  (stabilityai/sd-vae-ft-mse)
ComfyUI/models/mediapipe/face_landmarker.task
```
`models/checkpoints/LatentSync-1.6` (the place other LatentSync nodes use) is found too.

## Licenses
Code: Apache 2.0 (see NOTICE). LatentSync weights: OpenRAIL++-M, with its use restrictions.
