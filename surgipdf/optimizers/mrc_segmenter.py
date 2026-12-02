"""Optional Mixed Raster Content (MRC) foreground/background page segmenter."""

from __future__ import annotations

import cv2
import numpy as np
import pikepdf

from surgipdf.codecs.flate_indexed import zopfli_compress
from surgipdf.codecs.jbig2_codec import JBIG2Codec
from surgipdf.codecs.jp2_codec import JP2Codec
from surgipdf.config import CompressionConfig
from surgipdf.objects.base import (
    ObjectContext,
    ObjectResult,
    apply_codec_result,
    compute_downsampled_shape,
    decode_image_stream,
    resample_pixels,
)


def segment_mrc_layers(
    pixels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float] | None] | None:
    """Split mixed text+photo RGB/Gray page into (fg_mask, inpainted_bg, mean_fg_rgb).

    Returns None if the page is not suitable for clean MRC splitting.
    """
    if pixels.ndim == 2:
        rgb = np.stack([pixels, pixels, pixels], axis=2)
        gray = pixels
    else:
        rgb = pixels
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    h, w = gray.shape
    if min(h, w) < 128:
        return None

    # Morphological closing estimates local paper/photo background around dark strokes
    ksize = max(9, min(25, (min(h, w) // 40) | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, ksize))
    local_bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    diff = local_bg.astype(np.int16) - gray.astype(np.int16)

    # Strong local contrast dark strokes
    fg_mask = (diff > 24) & (gray < 175)
    fg_ratio = float(np.mean(fg_mask))
    if fg_ratio < 0.005 or fg_ratio > 0.45:
        return None

    # Inpaint only foreground stroke pixels (no dilation halo) so background JPEG2000 stays smooth
    bg_inpainted = cv2.inpaint(
        rgb, fg_mask.astype(np.uint8), inpaintRadius=2, flags=cv2.INPAINT_TELEA
    )

    # Check if foreground strokes are uniform dark ink or multi-color
    fg_pixels = rgb[fg_mask]
    fg_std = float(np.mean(np.std(fg_pixels, axis=0)))
    mean_rgb = tuple(float(x) / 255.0 for x in np.mean(fg_pixels, axis=0))
    if fg_std <= 35.0:
        return fg_mask, bg_inpainted, mean_rgb  # solid color stencil mask
    return fg_mask, bg_inpainted, None  # multi-color foreground layer


class MRCSegmenter:
    """Replaces MIXED_PAGE_MRC Image XObjects with a 1x1 Form XObject (JBIG2 FG + JPX BG)."""

    def __init__(self, config: CompressionConfig) -> None:
        self.config = config

    def try_segment_stream(
        self,
        stream: pikepdf.Stream,
        ctx: ObjectContext,
        min_dpi: float | None = None,
    ) -> ObjectResult | None:
        """Attempt MRC segmentation on an Image XObject; returns None to fall back to standard routing."""
        obj_id = f"{stream.objgen[0]}:{stream.objgen[1]}"
        raw_len = len(stream.read_raw_bytes())
        pixels = decode_image_stream(stream, ctx.mupdf_doc)
        if pixels is None:
            return None

        w = int(stream.get("/Width", pixels.shape[1]))
        h = int(stream.get("/Height", pixels.shape[0]))
        new_shape = compute_downsampled_shape(w, h, min_dpi, ctx.config.max_dpi)
        if new_shape is not None:
            pixels = resample_pixels(pixels, new_shape[0], new_shape[1], is_binary=False)
            w, h = new_shape

        seg = segment_mrc_layers(pixels)
        if seg is None:
            return None
        fg_mask, bg_inpainted, solid_rgb = seg

        # Downsample background layer to mrc_background_dpi when effective DPI exceeds target
        bg_img = bg_inpainted
        eff_dpi = min(min_dpi, ctx.config.max_dpi) if min_dpi else ctx.config.mrc_background_dpi
        if eff_dpi > ctx.config.mrc_background_dpi + 20.0:
            bg_scale = ctx.config.mrc_background_dpi / eff_dpi
            bg_w = max(16, int(round(w * bg_scale)))
            bg_h = max(16, int(round(h * bg_scale)))
            bg_img = resample_pixels(bg_inpainted, bg_w, bg_h, is_binary=False)

        bg_codec = JP2Codec(
            target_psnr_db=ctx.config.target_psnr_db,
            target_ms_ssim=ctx.config.target_ms_ssim,
        )
        bg_res = bg_codec.encode(bg_img)

        # Build foreground JBIG2 stream
        fg_jb2 = ctx.jbig2.encode(fg_mask, lossless=True)

        # Estimate total MRC footprint before mutating PDF
        est_total = len(bg_res.data) + len(fg_jb2.data) + 64
        if solid_rgb is None:
            # Smooth non-foreground pixels to mean fg color to eliminate edge ringing in JP2
            fg_only = pixels.copy()
            mean_fg = np.mean(pixels[fg_mask], axis=0).astype(np.uint8)
            fg_only[~fg_mask] = mean_fg
            fg_codec = JP2Codec(
                target_psnr_db=max(42.0, ctx.config.target_psnr_db),
                verify_quality=False,
            )
            fg_color_res = fg_codec.encode(fg_only)
            est_total += len(fg_color_res.data)
        else:
            fg_color_res = None

        if est_total >= raw_len and new_shape is None:
            return None

        # Only apply MRC if it achieves a net size gain over a single JPXDecode stream
        single_jpx = ctx.jp2.encode(pixels)
        if est_total >= len(single_jpx.data):
            return None

        # Construct Background & Foreground Image XObjects
        bg_stream = ctx.pdf.make_stream(b"")
        apply_codec_result(bg_stream, bg_res, preserve_imagemask=False)

        if fg_color_res is not None:
            # Foreground color image with 1-bit JBIG2 SMask (0=transparent, 1=opaque -> invert fg_mask)
            fg_smask_res = ctx.jbig2.encode(~fg_mask, lossless=True)
            fg_smask_stream = ctx.pdf.make_stream(b"")
            apply_codec_result(fg_smask_stream, fg_smask_res, preserve_imagemask=False)
            fg_stream = ctx.pdf.make_stream(b"")
            apply_codec_result(fg_stream, fg_color_res, preserve_imagemask=False)
            fg_stream["/SMask"] = fg_smask_stream
            form_ops = b"q 1 0 0 1 0 0 cm /Bg Do Q\nq 1 0 0 1 0 0 cm /Fg Do Q\n"
            total_written = (
                len(bg_stream.read_raw_bytes())
                + len(fg_stream.read_raw_bytes())
                + len(fg_smask_stream.read_raw_bytes())
            )
        else:
            r, g, b = solid_rgb  # type: ignore[misc]
            fg_stream = ctx.pdf.make_stream(b"")
            apply_codec_result(fg_stream, fg_jb2, preserve_imagemask=True)
            form_ops = (
                f"q 1 0 0 1 0 0 cm /Bg Do Q\n"
                f"q {r:.3f} {g:.3f} {b:.3f} rg 1 0 0 1 0 0 cm /Fg Do Q\n"
            ).encode("ascii")
            total_written = len(bg_stream.read_raw_bytes()) + len(fg_stream.read_raw_bytes())

        z_form = zopfli_compress(form_ops, iterations=ctx.config.zopfli_iterations)
        if total_written + len(z_form) >= raw_len and new_shape is None:
            return None

        # Replace original Image XObject in-place as a Form XObject over [0 0 1 1]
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

        final_bytes = total_written + len(stream.read_raw_bytes())
        return ObjectResult(
            object_id=obj_id,
            category="image_mrc",
            source_format="MixedPage",
            target_codec="mrc(jbig2+jpx)",
            decision="transformed",
            bytes_before=raw_len,
            bytes_after=final_bytes,
            reason="MRC segmented foreground JBIG2 + background JPX",
            min_dpi=min_dpi,
            downsampled=new_shape is not None,
        )

