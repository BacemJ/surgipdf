"""Optional Mixed Raster Content (MRC) foreground/background page segmenter.

v2 design (solid-ink pages): ink is modelled physically as  pixel = a*ink + (1-a)*background,
with `a` an anti-aliased coverage plane stored as a tiny 4-bit /SMask, and the background a
smooth, down-sampled JPXDecode layer. The background quality is found by a closed-loop search on
the *composited page* (not on the isolated layer), so bytes are only spent where the page needs them.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import pikepdf

from surgipdf.codecs.flate_indexed import zopfli_compress
from surgipdf.config import CompressionConfig
from surgipdf.metrics import compute_ms_ssim, compute_psnr_db
from surgipdf.objects.base import (
    ObjectContext,
    ObjectResult,
    apply_codec_result,
    compute_downsampled_shape,
    decode_image_stream,
    resample_pixels,
)


@dataclass
class MRCLayers:
    """Result of coverage-based segmentation of a solid-ink page."""

    coverage: np.ndarray  # float32 (H, W) in [0, 1]; 1 = full ink
    ink_rgb: tuple[float, float, float]  # 0..1
    hole: np.ndarray  # bool (H, W): pixels excluded from the background estimate
    fringe_ratio: float  # anti-aliased share of all ink pixels


def segment_mrc_coverage(pixels: np.ndarray) -> MRCLayers | None:
    """Estimate ink colour + anti-aliased coverage plane. None if the page is not solid-ink text."""
    if pixels.ndim == 2:
        rgb = np.stack([pixels, pixels, pixels], axis=2)
        gray = pixels
    else:
        rgb = pixels
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    h, w = gray.shape
    if min(h, w) < 128:
        return None

    ksize = max(9, min(25, (min(h, w) // 40) | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, ksize))
    local_bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel).astype(np.float32)
    g = gray.astype(np.float32)
    diff = local_bg - g

    strong = (diff > 40.0) & (gray < 175)
    strong_ratio = float(np.mean(strong))
    if strong_ratio < 0.003 or strong_ratio > 0.45:
        return None

    # Ink colour from the eroded stroke CORE: fringe pixels blend ink with the photo and would
    # inflate the spread, wrongly classifying solid ink as multi-colour.
    core = cv2.erode(strong.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    sample = rgb[core] if int(core.sum()) >= 64 else rgb[strong]
    if float(np.mean(np.std(sample, axis=0))) > 35.0:
        return None  # genuinely multi-colour foreground -> legacy colour-layer path
    ink = np.median(sample, axis=0).astype(np.float32)
    ink_g = float(np.median(gray[core])) if int(core.sum()) >= 64 else float(np.percentile(g[strong], 10))

    # Coverage a = (bg - pixel) / (bg - ink); only within 2 px of a strong stroke pixel so photo
    # texture/noise can never register as ink.
    near = cv2.dilate(strong.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    cov = np.clip(diff / np.maximum(local_bg - ink_g, 24.0), 0.0, 1.0)
    cov[~near] = 0.0
    cov[diff < 12.0] = 0.0

    ink_px = cov > 0.02
    n_ink = int(ink_px.sum())
    if n_ink == 0:
        return None
    fringe_ratio = float(np.sum(ink_px & (cov < 0.98))) / n_ink
    hole = cv2.dilate(ink_px.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    return MRCLayers(
        coverage=cov.astype(np.float32),
        ink_rgb=tuple(float(x) / 255.0 for x in ink),  # type: ignore[arg-type]
        hole=hole,
        fringe_ratio=fringe_ratio,
    )


def build_background(pixels: np.ndarray, hole: np.ndarray, scale: float) -> np.ndarray:
    """Ink-free background at `scale`: masked area average (no ghost text, no inpaint streaks)."""
    h, w = hole.shape
    bw = max(16, int(round(w * scale)))
    bh = max(16, int(round(h * scale)))
    valid = (~hole).astype(np.float32)
    px = pixels.astype(np.float32)
    if px.ndim == 2:
        px = px[:, :, None]
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    num = cv2.resize(px * valid[:, :, None], (bw, bh), interpolation=interp)
    den = cv2.resize(valid, (bw, bh), interpolation=interp)
    if num.ndim == 2:
        num = num[:, :, None]
    bg = num / np.maximum(den, 1e-3)[:, :, None]
    missing = den < 0.05  # window entirely covered by ink -> fill from neighbours
    out = np.clip(bg + 0.5, 0, 255).astype(np.uint8)
    if missing.any():
        out = cv2.inpaint(out, missing.astype(np.uint8), 3, cv2.INPAINT_TELEA)
    return out


def segment_mrc_layers(
    pixels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float] | None] | None:
    """Legacy splitter: (binary fg_mask, inpainted_bg, solid ink | None for multi-colour)."""
    if pixels.ndim == 2:
        rgb = np.stack([pixels, pixels, pixels], axis=2)
        gray = pixels
    else:
        rgb = pixels
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    h, w = gray.shape
    if min(h, w) < 128:
        return None

    ksize = max(9, min(25, (min(h, w) // 40) | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, ksize))
    local_bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    diff = local_bg.astype(np.int16) - gray.astype(np.int16)

    fg_mask = (diff > 24) & (gray < 175)
    fg_ratio = float(np.mean(fg_mask))
    if fg_ratio < 0.005 or fg_ratio > 0.45:
        return None

    bg_inpainted = cv2.inpaint(
        rgb, fg_mask.astype(np.uint8), inpaintRadius=2, flags=cv2.INPAINT_TELEA
    )
    core = cv2.erode(fg_mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    fg_pixels = rgb[core] if int(core.sum()) >= 64 else rgb[fg_mask]
    fg_std = float(np.mean(np.std(fg_pixels, axis=0)))
    ink = np.median(fg_pixels, axis=0)
    if fg_std <= 35.0:
        return fg_mask, bg_inpainted, tuple(float(x) / 255.0 for x in ink)
    return fg_mask, bg_inpainted, None


def _gate_metrics(ref: np.ndarray, cand: np.ndarray, factor: float) -> tuple[float, float]:
    """PSNR / MS-SSIM at the render resolution the user will see (>1 = upsampled render)."""
    if factor > 1.05:
        ref = cv2.resize(ref, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
        cand = cv2.resize(cand, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
    return compute_psnr_db(ref, cand), compute_ms_ssim(ref, cand)


class MRCSegmenter:
    """Replaces MIXED_PAGE_MRC Image XObjects with a 1x1 Form XObject (fg ink + JPX background)."""

    def __init__(self, config: CompressionConfig) -> None:
        self.config = config

    # ------------------------------------------------------------------ solid-ink (v2) path
    def _try_solid_ink(
        self,
        pixels: np.ndarray,
        layers: MRCLayers,
        ctx: ObjectContext,
        eff_dpi: float,
    ):
        """Closed-loop search for the cheapest solid-ink MRC encoding that passes the quality gate.

        Returns (bg_bytes, bg_small, bg_db, fg_codec_result, total_bytes, label) or None when no
        background quality / coverage depth can meet target_psnr_db and target_ms_ssim.
        """
        cfg = ctx.config
        h, w = pixels.shape[:2]
        rgb = pixels if pixels.ndim == 3 else np.stack([pixels] * 3, axis=2)
        bg_scale = min(1.0, cfg.mrc_background_dpi / eff_dpi) if eff_dpi > 0 else 1.0
        if eff_dpi <= cfg.mrc_background_dpi + 20.0:
            bg_scale = 1.0
        # A down-sampled background erases per-pixel texture/noise: if it cannot pass the
        # closed-loop gate at any quality, retry at full resolution before giving up.
        for scale in ([bg_scale] if bg_scale >= 1.0 else [bg_scale, 1.0]):
            found = self._search_background(pixels, rgb, layers, ctx, eff_dpi, scale, h, w)
            if found is not None:
                return found
        return None

    def _search_background(self, pixels, rgb, layers, ctx, eff_dpi, bg_scale, h, w):
        cfg = ctx.config
        bg_small = build_background(rgb, layers.hole, bg_scale)

        gate_factor = max(1.0, cfg.mrc_gate_dpi / eff_dpi) if eff_dpi > 0 else 1.0
        ink = np.array(layers.ink_rgb, dtype=np.float32) * 255.0

        # Fringe-aware foreground encoding: hard JBIG2 stencil only when edges are already crisp.
        use_stencil = layers.fringe_ratio < cfg.mrc_stencil_fringe_ratio or cfg.mrc_alpha_bits <= 1
        # A stencil that cannot pass the gate falls back to soft coverage
        bits_options = [1, cfg.mrc_alpha_bits] if use_stencil else [cfg.mrc_alpha_bits, 8]

        for bits in bits_options:
            if bits == 1:
                cov_q = (layers.coverage > 0.5).astype(np.float32)
            else:
                lv = (1 << bits) - 1
                cov_q = np.rint(layers.coverage * lv) / lv
            a = cov_q[:, :, None]

            def _compose(decoded: np.ndarray, a=a) -> np.ndarray:
                up = (
                    decoded
                    if decoded.shape[0] == h and decoded.shape[1] == w
                    else cv2.resize(decoded, (w, h), interpolation=cv2.INTER_LINEAR)
                )
                return np.clip(a * ink + (1.0 - a) * up.astype(np.float32) + 0.5, 0, 255).astype(
                    np.uint8
                )

            def accept_fast(decoded: np.ndarray, a=a) -> bool:
                comp = _compose(decoded, a)
                if compute_psnr_db(rgb, comp) < cfg.target_psnr_db:
                    return False
                # Evaluate MS-SSIM at native resolution during bisection; verify upscaled once below
                return compute_ms_ssim(rgb, comp) >= cfg.target_ms_ssim

            found = ctx.jp2.search_min_bytes(
                bg_small, accept_fast, lo_db=38.0, hi_db=56.0, tol_db=1.5
            )
            if found is None:
                continue
            bg_bytes, bg_db = found

            # Single upscaled gate check on converged candidate; bump dB slightly if needed
            if gate_factor > 1.05:
                from PIL import Image as _PILImage
                import io as _io

                for bump in (0.0, 1.0, 2.5, 4.5):
                    cand_bytes = (
                        bg_bytes if bump == 0.0 else ctx.jp2.encode_at_db(bg_small, bg_db + bump)
                    )
                    dec = np.array(_PILImage.open(_io.BytesIO(cand_bytes)).convert("RGB"))
                    comp = _compose(dec, a)
                    up_psnr, up_ssim = _gate_metrics(rgb, comp, gate_factor)
                    if up_psnr >= cfg.target_psnr_db and up_ssim >= cfg.target_ms_ssim:
                        bg_bytes = cand_bytes
                        bg_db = bg_db + bump
                        break
                else:
                    continue

            if bits == 1:
                fg_res = ctx.jbig2.encode(cov_q > 0.5, lossless=True)
                label = "stencil"
            else:
                fg_res = ctx.flate_indexed.encode_gray_levels(
                    np.rint(layers.coverage * ((1 << bits) - 1)).astype(np.uint8), bits
                )
                label = f"alpha{bits}"
            return bg_bytes, bg_small, bg_db, fg_res, len(bg_bytes) + len(fg_res.data), label
        return None

    # ------------------------------------------------------------------ main entry
    def try_segment_stream(
        self,
        stream: pikepdf.Stream,
        ctx: ObjectContext,
        min_dpi: float | None = None,
        predecoded_pixels: np.ndarray | None = None,
    ) -> ObjectResult | None:
        """Attempt MRC segmentation on an Image XObject; returns None to fall back to standard routing."""
        obj_id = f"{stream.objgen[0]}:{stream.objgen[1]}"
        raw_len = len(stream.read_raw_bytes())
        pixels = predecoded_pixels if predecoded_pixels is not None else decode_image_stream(stream, ctx.mupdf_doc)
        if pixels is None:
            return None

        w = int(stream.get("/Width", pixels.shape[1]))
        h = int(stream.get("/Height", pixels.shape[0]))
        new_shape = compute_downsampled_shape(w, h, min_dpi, ctx.config.max_dpi)
        if new_shape is not None:
            pixels = resample_pixels(pixels, new_shape[0], new_shape[1], is_binary=False)
            w, h = new_shape

        eff_dpi = min(min_dpi, ctx.config.max_dpi) if min_dpi else ctx.config.mrc_background_dpi

        layers = segment_mrc_coverage(pixels)
        if layers is not None:
            res = self._try_solid_ink(pixels, layers, ctx, eff_dpi)
            if res is not None:
                bg_bytes, _bg_small, bg_db, fg_res, est_total, label = res
                if est_total + 64 >= raw_len and new_shape is None:
                    return None
                return self._commit_solid(
                    stream, ctx, obj_id, raw_len, min_dpi, new_shape,
                    bg_bytes, _bg_small, fg_res, layers, label, bg_db,
                )
        return self._legacy_multicolour(stream, ctx, obj_id, raw_len, pixels, min_dpi, new_shape, w, h)

    def _commit_solid(
        self, stream, ctx, obj_id, raw_len, min_dpi, new_shape,
        bg_bytes, bg_small, fg_res, layers, label, bg_db,
    ) -> ObjectResult:
        from surgipdf.codecs.base import CodecResult

        bh, bw = bg_small.shape[:2]
        bg_res = CodecResult(
            data=bg_bytes, pdf_filter="/JPXDecode", bits_per_component=8,
            color_space="/DeviceRGB", width=bw, height=bh, lossless=False, codec_name="jp2-97",
        )
        bg_stream = ctx.pdf.make_stream(b"")
        apply_codec_result(bg_stream, bg_res, preserve_imagemask=False)
        bg_stream["/Interpolate"] = True  # smooth up-scaling of the low-res background

        r, g, b = layers.ink_rgb
        if label == "stencil":
            fg_stream = ctx.pdf.make_stream(b"")
            apply_codec_result(fg_stream, fg_res, preserve_imagemask=True)
            form_ops = (
                f"q 1 0 0 1 0 0 cm /Bg Do Q\n"
                f"q {r:.3f} {g:.3f} {b:.3f} rg 1 0 0 1 0 0 cm /Fg Do Q\n"
            ).encode("ascii")
            fg_bytes = len(fg_stream.read_raw_bytes())
        else:
            # 1x1 solid-ink image + full-size N-bit coverage /SMask (sizes may differ per ISO 32000)
            ink_bytes = bytes(int(round(v * 255)) for v in (r, g, b))
            fg_stream = ctx.pdf.make_stream(ink_bytes)
            fg_stream["/Type"] = pikepdf.Name.XObject
            fg_stream["/Subtype"] = pikepdf.Name.Image
            fg_stream["/Width"] = 1
            fg_stream["/Height"] = 1
            fg_stream["/ColorSpace"] = pikepdf.Name.DeviceRGB
            fg_stream["/BitsPerComponent"] = 8
            sm = ctx.pdf.make_stream(b"")
            apply_codec_result(sm, fg_res, preserve_imagemask=False)
            fg_stream["/SMask"] = sm
            form_ops = b"q 1 0 0 1 0 0 cm /Bg Do Q\nq 1 0 0 1 0 0 cm /Fg Do Q\n"
            fg_bytes = len(sm.read_raw_bytes()) + len(ink_bytes)

        z_form = zopfli_compress(form_ops, iterations=ctx.config.zopfli_iterations)
        for k in list(stream.keys()):
            if str(k) not in ("/Length", "/Filter", "/DecodeParms"):
                del stream[k]
        stream.write(z_form, filter=pikepdf.Name.FlateDecode)
        if "/DecodeParms" in stream:
            del stream["/DecodeParms"]
        stream["/Type"] = pikepdf.Name.XObject
        stream["/Subtype"] = pikepdf.Name.Form
        stream["/FormType"] = 1
        stream["/BBox"] = pikepdf.Array([0, 0, 1, 1])
        stream["/Resources"] = pikepdf.Dictionary(
            XObject=pikepdf.Dictionary(Bg=bg_stream, Fg=fg_stream)
        )
        final_bytes = len(bg_bytes) + fg_bytes + len(stream.read_raw_bytes())
        return ObjectResult(
            object_id=obj_id,
            category="image_mrc",
            source_format="MixedPage",
            target_codec=f"mrc({label}+jpx@{bg_db:.1f}dB)",
            decision="transformed",
            bytes_before=raw_len,
            bytes_after=final_bytes,
            reason="MRC solid-ink coverage layer + closed-loop JPX background",
            min_dpi=min_dpi,
            downsampled=new_shape is not None,
        )

    # ------------------------------------------------------------------ legacy multi-colour path
    def _legacy_multicolour(self, stream, ctx, obj_id, raw_len, pixels, min_dpi, new_shape, w, h):
        from surgipdf.codecs.jp2_codec import JP2Codec

        seg = segment_mrc_layers(pixels)
        if seg is None:
            return None
        fg_mask, bg_inpainted, solid_rgb = seg
        if solid_rgb is not None:
            return None  # solid-ink pages are handled (and gated) by the v2 path above

        bg_img = bg_inpainted
        eff_dpi = min(min_dpi, ctx.config.max_dpi) if min_dpi else ctx.config.mrc_background_dpi
        if eff_dpi > ctx.config.mrc_background_dpi + 20.0:
            bg_scale = ctx.config.mrc_background_dpi / eff_dpi
            bg_img = resample_pixels(
                bg_inpainted, max(16, int(round(w * bg_scale))), max(16, int(round(h * bg_scale))),
                is_binary=False,
            )
        bg_res = JP2Codec(ctx.config.target_psnr_db, ctx.config.target_ms_ssim).encode(bg_img)
        fg_jb2 = ctx.jbig2.encode(fg_mask, lossless=True)
        fg_only = pixels.copy()
        fg_only[~fg_mask] = np.mean(pixels[fg_mask], axis=0).astype(np.uint8)
        fg_color_res = JP2Codec(max(42.0, ctx.config.target_psnr_db), verify_quality=False).encode(fg_only)
        est_total = len(bg_res.data) + len(fg_jb2.data) + len(fg_color_res.data) + 64
        if est_total >= raw_len and new_shape is None:
            return None
        if est_total >= len(ctx.jp2.encode(pixels).data):
            return None

        bg_stream = ctx.pdf.make_stream(b"")
        apply_codec_result(bg_stream, bg_res, preserve_imagemask=False)
        fg_smask_res = ctx.jbig2.encode(~fg_mask, lossless=True)
        fg_smask_stream = ctx.pdf.make_stream(b"")
        apply_codec_result(fg_smask_stream, fg_smask_res, preserve_imagemask=False)
        fg_stream = ctx.pdf.make_stream(b"")
        apply_codec_result(fg_stream, fg_color_res, preserve_imagemask=False)
        fg_stream["/SMask"] = fg_smask_stream
        form_ops = b"q 1 0 0 1 0 0 cm /Bg Do Q\nq 1 0 0 1 0 0 cm /Fg Do Q\n"
        total_written = (
            len(bg_stream.read_raw_bytes()) + len(fg_stream.read_raw_bytes())
            + len(fg_smask_stream.read_raw_bytes())
        )
        z_form = zopfli_compress(form_ops, iterations=ctx.config.zopfli_iterations)
        if total_written + len(z_form) >= raw_len and new_shape is None:
            return None
        for k in list(stream.keys()):
            if str(k) not in ("/Length", "/Filter", "/DecodeParms"):
                del stream[k]
        stream.write(z_form, filter=pikepdf.Name.FlateDecode)
        if "/DecodeParms" in stream:
            del stream["/DecodeParms"]
        stream["/Type"] = pikepdf.Name.XObject
        stream["/Subtype"] = pikepdf.Name.Form
        stream["/FormType"] = 1
        stream["/BBox"] = pikepdf.Array([0, 0, 1, 1])
        stream["/Resources"] = pikepdf.Dictionary(
            XObject=pikepdf.Dictionary(Bg=bg_stream, Fg=fg_stream)
        )
        return ObjectResult(
            object_id=obj_id,
            category="image_mrc",
            source_format="MixedPage",
            target_codec="mrc(colour-layer)",
            decision="transformed",
            bytes_before=raw_len,
            bytes_after=total_written + len(stream.read_raw_bytes()),
            reason="MRC multi-colour foreground layer + JPX background",
            min_dpi=min_dpi,
            downsampled=new_shape is not None,
        )
