"""Vidlamp Lip Sync engine: LatentSync (ByteDance, Apache 2.0) run directly on ComfyUI's frames.

What is different from the original pipeline and from the other ComfyUI nodes:
  * the video is never written to a file and read back: no re-compression, the frames stay the ones that came in;
  * only the mouth area goes back into the frame, with a soft edge: every other pixel is the original one;
  * the face is found with MediaPipe (see face.py), the alignment runs in float32 (in float16 the positions of an
    HD frame lose whole pixels);
  * no ffmpeg program and no ffmpeg-python: the audio arrives as a waveform.
The diffusion part (UNet, Whisper features, masks, scheduler) is the original one, unchanged."""
import math
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange

_HERE = os.path.dirname(os.path.abspath(__file__))
VAE_SCALE = 0.18215
SAMPLE_RATE = 16000
BATCH_FRAMES = 16          # the model works on 16 frames at a time
VAE_CHUNK = 4              # frames the VAE encodes/decodes at a time (keeps the video memory low)
VERSIONS = {               # name shown in the node -> (folder name, config)
    "LatentSync 1.6 (512 px, 12 GB)": ("LatentSync-1.6", "stage2_512.yaml"),
    "LatentSync 1.5 (256 px, 8 GB)": ("LatentSync-1.5", "stage2.yaml"),
}


class NoFaceError(RuntimeError):
    pass


class LipSyncEngine:
    def __init__(self, ckpt_dir: str, config_name: str, face_task_path: str, device="cuda", dtype=torch.float16):
        from diffusers import AutoencoderKL, DDIMScheduler
        from omegaconf import OmegaConf

        from .face import FaceFinder
        from .latentsync.models.unet import UNet3DConditionModel
        from .latentsync.utils.affine_transform import AlignRestore
        from .latentsync.whisper.audio2feature import Audio2Feature

        config = OmegaConf.load(os.path.join(_HERE, "configs", "unet", config_name))
        self.res = int(config.data.resolution)
        self.device = torch.device(device)
        self.dtype = dtype

        for nome in ("latentsync_unet.pt", os.path.join("whisper", "tiny.pt"), os.path.join("vae", "config.json")):
            if not os.path.exists(os.path.join(ckpt_dir, nome)):
                raise FileNotFoundError(f"Lip sync model file missing: {os.path.join(ckpt_dir, nome)}")

        self.scheduler = DDIMScheduler(beta_end=0.012, beta_schedule="scaled_linear", beta_start=0.00085,
                                       clip_sample=False, num_train_timesteps=1000, prediction_type="epsilon",
                                       set_alpha_to_one=False, steps_offset=1)
        self.audio_encoder = Audio2Feature(model_path=os.path.join(ckpt_dir, "whisper", "tiny.pt"), device=str(device),
                                           num_frames=config.data.num_frames,
                                           audio_feat_length=list(config.data.audio_feat_length))
        self.vae = AutoencoderKL.from_pretrained(os.path.join(ckpt_dir, "vae"), torch_dtype=dtype,
                                                 local_files_only=True).eval()
        self.unet, _ = UNet3DConditionModel.from_pretrained(OmegaConf.to_container(config.model),
                                                            os.path.join(ckpt_dir, "latentsync_unet.pt"), device="cpu")
        self.unet = self.unet.to(dtype=dtype).eval()
        self.faces = FaceFinder(face_task_path)
        self._AlignRestore = AlignRestore

        maschera = cv2.imread(os.path.join(_HERE, "latentsync", "utils", "mask.png"))
        maschera = cv2.cvtColor(maschera, cv2.COLOR_BGR2RGB)
        maschera = cv2.resize(maschera, (self.res, self.res), interpolation=cv2.INTER_LANCZOS4) / 255.0
        self.keep_mask = rearrange(torch.from_numpy(maschera), "h w c -> c h w").float()   # 1 = pixel kept as it is
        self.on_gpu = False

    # ------------------------------------------------------------------ memory
    def to_gpu(self):
        if not self.on_gpu:
            self.vae.to(self.device)
            self.unet.to(self.device)
            self.audio_encoder.model.to(self.device)
            self.on_gpu = True

    def to_cpu(self):
        if self.on_gpu:
            self.vae.to("cpu")
            self.unet.to("cpu")
            self.audio_encoder.model.to("cpu")
            self.on_gpu = False
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # ------------------------------------------------------------------ audio
    def _audio_chunks(self, wave: np.ndarray, fps: float, n: int):
        try:
            feat = self.audio_encoder.audio2feat(np.ascontiguousarray(wave, dtype=np.float32))
        except ValueError as exc:   # Whisper found no segment at all
            raise RuntimeError("No sound found in the audio: nothing to sync the lips to.") from exc
        chunks = self.audio_encoder.feature2chunks(feature_array=feat, fps=fps)
        chunks = chunks[:n]
        while len(chunks) < n:
            chunks.append(chunks[-1])
        return chunks

    # ------------------------------------------------------------------ faces
    def find_faces(self, frames: torch.Tensor, indici: list):
        """Finds the face in the frames (MediaPipe, CPU) and cuts the aligned face crops.
        Returns (crops: list of 3 x res x res uint8, paste data)."""
        _, H, W, _ = frames.shape
        dev = self.device
        # found once per source frame, aligned in output order (the alignment smooths over time)
        def rgb_di(i):                                    # one frame as uint8, made when needed and not kept
            return (frames[i].clamp(0, 1) * 255).round().to(torch.uint8).numpy()

        trovati = {i: self.faces(rgb_di(i)) for i in sorted(set(indici))}
        con_volto = [i for i in trovati if trovati[i] is not None]
        if not con_volto:
            raise NoFaceError("No face found in the video: the person's face must be visible.")

        restorer = self._AlignRestore(resolution=self.res, device=dev, dtype=torch.float32)
        fw, fh = restorer.face_size                       # size of the aligned face before the square resize
        crops, matrici, ovali, punti, senza = [], [], [], [], set()
        for k, i in enumerate(indici):
            volto = trovati[i]
            if volto is None:                             # diffusion still needs an input: the nearest frame with a face
                senza.add(k)
                i = min(con_volto, key=lambda j: abs(j - i))
                volto = trovati[i]
            tre, ovale = volto
            crop, M = restorer.align_warp_face(rgb_di(i), landmarks3=np.round(tre), smooth=True)
            crop = cv2.resize(crop, (self.res, self.res), interpolation=cv2.INTER_LANCZOS4)
            crops.append(torch.from_numpy(crop).permute(2, 0, 1))
            matrici.append(M.float())
            ovali.append(ovale)
            punti.append(tre)

        incolla = {"matrici": [m.cpu() for m in matrici], "ovali": ovali, "punti": punti, "senza": senza,
                   "indici": indici, "fh": fh, "fw": fw, "res": self.res, "H": H, "W": W}
        return crops, incolla

    # ------------------------------------------------------------------ main
    @torch.no_grad()
    def run(self, frames: torch.Tensor, wave: np.ndarray, fps: float = 25.0, steps: int = 20, lip_strength: float = 1.5,
            seed: int = 42, area: str = "mouth and jaw", sharpen: float = 0.0, length: str = "audio",
            progress=None):
        """frames: N x H x W x 3 float 0..1 (ComfyUI IMAGE). wave: mono waveform at 16 kHz.
        Returns (frames out, generated face crops, how many frames had no face, paste data).
        The paste data lets `paste` put other face crops (for example the same crops after an enhancer) into the
        frames, with the same mouth-only area."""
        n_src, H, W, _ = frames.shape
        if length == "video":
            n = n_src
            voluti = int(round(n / fps * SAMPLE_RATE))
            wave = wave[:voluti] if len(wave) >= voluti else np.concatenate([wave, np.zeros(voluti - len(wave), wave.dtype)])
        else:
            n = max(1, int(len(wave) / SAMPLE_RATE * fps))
        # the source video goes forward and back until it is as long as the speech
        giro = list(range(n_src)) + list(range(n_src - 2, 0, -1)) if n_src > 1 else [0]
        indici = [giro[i % len(giro)] for i in range(n)]

        self.to_gpu()
        dev, dt = self.device, self.dtype
        chunks = self._audio_chunks(wave, fps, n)

        crops, incolla = self.find_faces(frames, indici)
        fh, fw, senza = incolla["fh"], incolla["fw"], incolla["senza"]

        keep = self.keep_mask.to(dev, dt)
        gen_rumore = torch.Generator(device=dev).manual_seed(int(seed))
        r8 = self.res // 8
        rumore = torch.randn((1, 4, 1, r8, r8), generator=gen_rumore, device=dev, dtype=dt)
        do_cfg = lip_strength > 1.0
        self.scheduler.set_timesteps(steps, device=dev)
        timesteps = self.scheduler.timesteps

        # the result starts as a copy of the frames (the input is never changed: ComfyUI keeps it for other nodes)
        out = frames[indici] if n != n_src or indici != list(range(n_src)) else frames.clone()
        facce_out = torch.zeros((n, self.res, self.res, 3), dtype=torch.float32)
        lotti = math.ceil(n / BATCH_FRAMES)
        fatto, totale = 0, lotti * steps
        for b in range(lotti):
            a, z = b * BATCH_FRAMES, min((b + 1) * BATCH_FRAMES, n)
            f = z - a
            pv = torch.stack(crops[a:z]).to(dev, dt) / 255.0 * 2.0 - 1.0            # f x 3 x res x res, -1..1
            masked = pv * keep
            emb = torch.stack(chunks[a:z]).to(dev, dt)
            emb_vuoto = torch.zeros_like(emb) if do_cfg else None

            m_lat = F.interpolate(keep[0:1].unsqueeze(0).expand(f, 1, -1, -1).float(), size=(r8, r8)).to(dt)
            m_lat = rearrange(m_lat, "f c h w -> 1 c f h w")
            masked_lat = rearrange(self._encode(masked, gen_rumore), "f c h w -> 1 c f h w")
            ref_lat = rearrange(self._encode(pv, gen_rumore), "f c h w -> 1 c f h w")

            lat = rumore.repeat(1, 1, f, 1, 1) * self.scheduler.init_noise_sigma
            for t in timesteps:
                x = self.scheduler.scale_model_input(lat, t)
                x = torch.cat([x, m_lat, masked_lat, ref_lat], dim=1)
                eps = self.unet(x, t, encoder_hidden_states=emb).sample
                if do_cfg:      # the pass without audio runs on its own: half the video memory of a doubled batch
                    e0 = self.unet(x, t, encoder_hidden_states=emb_vuoto).sample
                    eps = e0 + lip_strength * (eps - e0)
                    del e0
                del x
                lat = self.scheduler.step(eps, t, lat, eta=0.0).prev_sample
                fatto += 1
                if progress is not None:
                    # (27/11/2026) il fotogramma del blocco con la zona rifatta in rosso, per l'anteprima dal vivo: chi
                    # riceve la funzione la chiama solo se la mostra (disegnarla costa un fotogramma)
                    kk = a + min(f - 1, (fatto - 1) % len(timesteps) * f // len(timesteps))
                    progress(fatto, totale, lambda kk=kk: self.zona(frames, incolla, area, kk))

            lat = rearrange(lat / VAE_SCALE, "b c f h w -> (b f) c h w")
            dec = torch.cat([self.vae.decode(lat[j:j + VAE_CHUNK]).sample for j in range(0, f, VAE_CHUNK)])
            dec = dec * (1 - keep) + pv * keep                                       # inside the crop: only the mouth area is new
            dec = (dec.float() / 2 + 0.5).clamp(0, 1)
            del masked_lat, ref_lat, m_lat, lat, emb, emb_vuoto, masked

            if sharpen > 0:
                dec = (dec + float(sharpen) * (dec - _blur(dec, 5))).clamp(0, 1)
            facce_out[a:z] = dec.permute(0, 2, 3, 1).cpu()
            self._paste_range(out, dec, incolla, a, area)
            del dec, pv
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        return out, facce_out, len(senza), incolla

    # ------------------------------------------------------------------ paste
    def _alpha_crop(self, fh, fw, dev):
        """The part of the crop that goes back into the frame: the area the model redraws, with a soft edge."""
        gen = ((1.0 - self.keep_mask[0:1]).unsqueeze(0).to(dev) > 0.5).float()      # 1 x 1 x res x res
        alpha = _blur(gen, int(self.res * 0.05) | 1)
        return F.interpolate(alpha, size=(fh, fw), mode="bilinear", align_corners=False)

    def _paste_range(self, out, facce, incolla, primo, area):
        """facce: f x 3 x h x w (0..1, on the device) for the frames primo, primo+1, ... Only the mouth area goes
        back into `out` (changed in place); every other pixel stays as it is."""
        import kornia
        dev = facce.device
        fh, fw, H, W = incolla["fh"], incolla["fw"], incolla["H"], incolla["W"]
        alpha_crop = self._alpha_crop(fh, fw, dev)
        for j in range(facce.shape[0]):
            kk = primo + j
            if kk in incolla["senza"]:
                continue
            inv = kornia.geometry.transform.invert_affine_transform(incolla["matrici"][kk].to(dev))
            viso = F.interpolate(facce[j:j + 1].float(), size=(fh, fw), mode="bicubic", align_corners=False,
                                 antialias=True)
            viso = kornia.geometry.transform.warp_affine(viso, inv, (H, W), mode="bicubic", padding_mode="zeros")
            alpha = self._alpha_frame(incolla, kk, area, alpha_crop, inv)
            orig = out[kk].to(dev).permute(2, 0, 1)
            misto = orig + alpha * (viso[0].clamp(0, 1) - orig)
            out[kk] = misto.permute(1, 2, 0).cpu()

    def _alpha_frame(self, incolla, kk, area, alpha_crop, inv):
        """1 x H x W: how much of frame kk is replaced (0 = original pixel, 1 = new mouth)."""
        import kornia
        H, W = incolla["H"], incolla["W"]
        alpha = kornia.geometry.transform.warp_affine(alpha_crop, inv, (H, W), mode="bilinear",
                                                      padding_mode="zeros")[0]
        if area == "mouth and jaw":
            alpha = alpha * _face_area(incolla["ovali"][kk], H, W).to(alpha.device)
        return alpha

    @torch.no_grad()
    def zona(self, frames: torch.Tensor, incolla: dict, area: str, kk: int):
        """One frame (kk = position in the result) with the area that is replaced in red: for the live preview."""
        return self.preview(frames, incolla, area, every=1, solo=kk)[0]

    @torch.no_grad()
    def preview(self, frames: torch.Tensor, incolla: dict, area: str = "mouth and jaw", every: int = 1, solo=None):
        """What the node found, drawn on the frames: the area that is replaced (red), the outline of the face found
        by MediaPipe (green), the three points the face is aligned on (yellow: the two eyebrows, the nose).
        every: 1 = all the frames, 5 = one frame every 5 (lighter)."""
        import kornia
        dev = self.device
        alpha_crop = self._alpha_crop(incolla["fh"], incolla["fw"], dev)
        fuori = []
        quali = [solo] if solo is not None else range(0, len(incolla["indici"]), max(1, int(every)))
        for kk in quali:
            img = frames[incolla["indici"][kk]].clone()
            if kk in incolla["senza"]:
                img = img * 0.5                                   # no face in this frame: left as it is, shown darker
            else:
                inv = kornia.geometry.transform.invert_affine_transform(incolla["matrici"][kk].to(dev))
                a = self._alpha_frame(incolla, kk, area, alpha_crop, inv).cpu().permute(1, 2, 0) * 0.55
                img = img * (1 - a) + torch.tensor([1.0, 0.1, 0.1]) * a
                tela = np.ascontiguousarray((img.clamp(0, 1) * 255).round().to(torch.uint8).numpy())
                spess = max(1, round(incolla["W"] / 700))
                cv2.polylines(tela, [np.round(incolla["ovali"][kk]).astype(np.int32)], True, (60, 220, 90), spess,
                              cv2.LINE_AA)
                for x, y in incolla["punti"][kk]:
                    cv2.circle(tela, (int(round(x)), int(round(y))), spess * 3, (255, 220, 0), -1, cv2.LINE_AA)
                img = torch.from_numpy(tela).float() / 255.0
            fuori.append(img)
        return torch.stack(fuori)

    @torch.no_grad()
    def paste(self, frames: torch.Tensor, faces: torch.Tensor, incolla: dict, area: str = "mouth and jaw"):
        """Puts face crops (n x h x w x 3, any size: they may come back larger from an enhancer) into the ORIGINAL
        frames, mouth area only. frames: the same video given to run."""
        n = len(incolla["indici"])
        if faces.shape[0] != n:
            raise RuntimeError(f"The faces are {faces.shape[0]} but the lip sync made {n}: connect all of them, in order.")
        if frames.shape[1] != incolla["H"] or frames.shape[2] != incolla["W"]:
            raise RuntimeError("These are not the frames the lip sync worked on (different size).")
        out = frames[incolla["indici"]]
        if out.data_ptr() == frames.data_ptr():
            out = out.clone()
        for a in range(0, n, BATCH_FRAMES):
            blocco = faces[a:a + BATCH_FRAMES].to(self.device).permute(0, 3, 1, 2)
            self._paste_range(out, blocco, incolla, a, area)
        return out

    def _encode(self, x, generator):
        """VAE encode a few frames at a time. The random part is drawn once for the whole batch, exactly as when the
        batch was encoded in one go: the result does not change with the size of the pieces."""
        rumore = torch.randn((x.shape[0], 4, x.shape[2] // 8, x.shape[3] // 8), generator=generator, device=x.device,
                             dtype=x.dtype)
        pezzi = []
        for j in range(0, x.shape[0], VAE_CHUNK):
            d = self.vae.encode(x[j:j + VAE_CHUNK]).latent_dist
            pezzi.append(d.mean + d.std * rumore[j:j + VAE_CHUNK])
        return torch.cat(pezzi) * VAE_SCALE


def _blur(x: torch.Tensor, k: int) -> torch.Tensor:
    """Gaussian blur of a B x C x H x W tensor, kernel k (odd)."""
    sigma = 0.3 * ((k - 1) * 0.5 - 1) + 0.8
    g = torch.arange(k, device=x.device, dtype=torch.float32) - (k - 1) / 2
    g = torch.exp(-(g ** 2) / (2 * sigma ** 2))
    g = (g / g.sum()).to(x.dtype)
    c = x.shape[1]
    x = F.pad(x, (k // 2, k // 2, k // 2, k // 2), mode="replicate")
    x = F.conv2d(x, g.view(1, 1, 1, k).expand(c, 1, 1, k), groups=c)
    return F.conv2d(x, g.view(1, 1, k, 1).expand(c, 1, k, 1), groups=c)


def _face_area(ovale: np.ndarray, H: int, W: int) -> torch.Tensor:
    """1 x H x W mask of the face outline, a little wider and with room below the chin (the jaw drops when the mouth
    opens), soft edge. Keeps neck, hair and background beside the face untouched."""
    c = ovale.mean(axis=0)
    p = (ovale - c) * 1.08
    p[:, 1] = np.where(p[:, 1] > 0, p[:, 1] * 1.18, p[:, 1])
    p = p + c
    m = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(m, [np.round(p).astype(np.int32)], 255)
    k = max(3, int(np.ptp(ovale[:, 0]) * 0.08) | 1)
    m = cv2.GaussianBlur(m, (k, k), 0)
    return torch.from_numpy(m).float().div(255.0).unsqueeze(0)
