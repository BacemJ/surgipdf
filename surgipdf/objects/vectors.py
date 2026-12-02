"""Vector & content stream optimizer: coordinate rounding, /CropBox culling, and Zopfli."""

from __future__ import annotations

import math
from decimal import Decimal
from typing import Any

import pikepdf

from surgipdf.analyzers.ctm_dpi import _IDENTITY, _mat_mul, _to_float
from surgipdf.codecs.flate_indexed import zopfli_compress
from surgipdf.codecs.future_codecs import BrotliCodec
from surgipdf.config import CompressionConfig
from surgipdf.telemetry import ObjectEvent

_PATH_BUILD_OPS = {"m", "l", "c", "v", "y", "re", "h"}
_PATH_PAINT_OPS = {"S", "s", "f", "F", "f*", "B", "B*", "b", "b*", "n"}
_CLIP_OPS = {"W", "W*"}
_COORD_ROUND_OPS = {
    "m", "l", "c", "v", "y", "re", "w", "M", "i", "Td", "TD", "Tc", "Tw", "Tz", "TL", "Ts",
    "rg", "RG", "g", "G", "k", "K", "sc", "SC", "scn", "SCN",
}
_MATRIX_OPS = {"cm", "Tm"}


def _round_num(val: Any, decimals: int) -> Any:
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    if isinstance(val, (float, Decimal)):
        f = round(float(val), decimals)
        if f == -0.0:
            f = 0.0
        if f.is_integer():
            return int(f)
        return f
    return val


def _get_effective_cropbox(page: pikepdf.Page | pikepdf.Dictionary) -> tuple[float, float, float, float] | None:
    """Resolve effective /CropBox or inherited /MediaBox for a PDF page."""
    cur: Any = page.obj if isinstance(page, pikepdf.Page) else page
    crop: Any = None
    media: Any = None
    while isinstance(cur, pikepdf.Dictionary):
        if crop is None and "/CropBox" in cur:
            crop = cur.get("/CropBox")
        if media is None and "/MediaBox" in cur:
            media = cur.get("/MediaBox")
        if crop is not None:
            break
        cur = cur.get("/Parent")
    box = crop or media
    if isinstance(box, pikepdf.Array) and len(box) == 4:
        x0, y0, x1, y1 = (_to_float(box[i]) for i in range(4))
        return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)
    return None


def _transform_pt(
    ctm: tuple[float, float, float, float, float, float], x: float, y: float
) -> tuple[float, float]:
    a, b, c, d, e, f = ctm
    return a * x + c * y + e, b * x + d * y + f


def _extract_path_points(
    path_ops: list[tuple[list[Any], pikepdf.Operator]]
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for operands, op in path_ops:
        name = str(op)
        if name in ("m", "l") and len(operands) >= 2:
            pts.append((_to_float(operands[0]), _to_float(operands[1])))
        elif name == "c" and len(operands) >= 6:
            pts.append((_to_float(operands[0]), _to_float(operands[1])))
            pts.append((_to_float(operands[2]), _to_float(operands[3])))
            pts.append((_to_float(operands[4]), _to_float(operands[5])))
        elif name in ("v", "y") and len(operands) >= 4:
            pts.append((_to_float(operands[0]), _to_float(operands[1])))
            pts.append((_to_float(operands[2]), _to_float(operands[3])))
        elif name == "re" and len(operands) >= 4:
            x = _to_float(operands[0])
            y = _to_float(operands[1])
            w = _to_float(operands[2])
            h = _to_float(operands[3])
            pts.extend([(x, y), (x + w, y), (x, y + h), (x + w, y + h)])
    return pts


def _is_bbox_disjoint(
    pts: list[tuple[float, float]],
    ctm: tuple[float, float, float, float, float, float],
    cropbox: tuple[float, float, float, float],
    margin: float,
) -> bool:
    if not pts:
        return False
    tpts = [_transform_pt(ctm, x, y) for x, y in pts]
    xs = [p[0] for p in tpts]
    ys = [p[1] for p in tpts]
    px0, px1 = min(xs) - margin, max(xs) + margin
    py0, py1 = min(ys) - margin, max(ys) + margin
    cx0, cy0, cx1, cy1 = cropbox
    return px1 < cx0 or px0 > cx1 or py1 < cy0 or py0 > cy1


class VectorContentOptimizer:
    """Rounds vector coordinates, culls off-page paths, and Zopfli-compresses content streams."""

    def __init__(self, config: CompressionConfig) -> None:
        self.config = config
        self._brotli = BrotliCodec() if config.use_future_brotli else None

    def optimize(self, pdf: pikepdf.Pdf) -> list[ObjectEvent]:
        events: list[ObjectEvent] = []
        if not self.config.enable_vector_optimization:
            return events

        visited_streams: set[tuple[int, int]] = set()

        for page in pdf.pages:
            cropbox = _get_effective_cropbox(page) if self.config.cull_offpage_paths else None
            contents = page.get("/Contents")
            if isinstance(contents, pikepdf.Stream):
                self._optimize_stream(contents, cropbox, visited_streams, events, category="content")
            elif isinstance(contents, pikepdf.Array):
                # Multiple content streams share CTM across boundaries, so avoid cross-stream CTM culling
                for item in contents:
                    if isinstance(item, pikepdf.Stream):
                        self._optimize_stream(item, None, visited_streams, events, category="content")

            # Also optimize Form XObjects (with coordinate rounding + Zopfli)
            res = page.get("/Resources")
            self._walk_forms(res, visited_streams, events, set())

        return events

    def _walk_forms(
        self,
        resources: Any,
        visited_streams: set[tuple[int, int]],
        events: list[ObjectEvent],
        seen_forms: set[tuple[int, int]],
    ) -> None:
        if not isinstance(resources, pikepdf.Dictionary):
            return
        xobjs = resources.get("/XObject")
        if not isinstance(xobjs, pikepdf.Dictionary):
            return
        for obj in xobjs.values():
            if not isinstance(obj, pikepdf.Stream):
                continue
            if obj.get("/Subtype") != pikepdf.Name.Form:
                continue
            og = obj.objgen
            if og in seen_forms:
                continue
            seen_forms.add(og)
            self._optimize_stream(obj, None, visited_streams, events, category="vector_form")
            self._walk_forms(obj.get("/Resources"), visited_streams, events, seen_forms)

    def _optimize_stream(
        self,
        stream: pikepdf.Stream,
        cropbox: tuple[float, float, float, float] | None,
        visited_streams: set[tuple[int, int]],
        events: list[ObjectEvent],
        category: str,
    ) -> None:
        og = stream.objgen
        if og in visited_streams:
            return
        visited_streams.add(og)
        obj_id = f"{og[0]}:{og[1]}"
        orig_raw_len = len(stream.read_raw_bytes())

        try:
            ops = list(pikepdf.parse_content_stream(stream))
        except Exception:
            return

        cleaned_ops, culled_paths = self._rewrite_instructions(ops, cropbox)
        try:
            new_uncompressed = pikepdf.unparse_content_stream(cleaned_ops)
        except Exception:
            return

        if self.config.use_future_brotli and self._brotli is not None and self._brotli.is_available():
            target_filter = pikepdf.Name.BrotliDecode
            compressed = self._brotli.encode(new_uncompressed).data
            codec_label = "brotli-future"
        else:
            target_filter = pikepdf.Name.FlateDecode
            compressed = zopfli_compress(
                new_uncompressed, iterations=self.config.zopfli_iterations
            )
            codec_label = "zopfli"

        if len(compressed) < orig_raw_len:
            stream.write(compressed, filter=target_filter)
            if "/DecodeParms" in stream:
                del stream["/DecodeParms"]
            new_len = len(stream.read_raw_bytes())
            note = f"rounded coords ({codec_label})"
            if culled_paths > 0:
                note += f", culled {culled_paths} off-page paths"
            events.append(
                ObjectEvent(
                    object_id=obj_id,
                    category=category,
                    source_format="ContentStream",
                    target_codec=codec_label,
                    decision="transformed",
                    bytes_before=orig_raw_len,
                    bytes_after=new_len,
                    reason=note,
                )
            )
        else:
            events.append(
                ObjectEvent(
                    object_id=obj_id,
                    category=category,
                    source_format="ContentStream",
                    target_codec="skip",
                    decision="rolled_back",
                    bytes_before=orig_raw_len,
                    bytes_after=orig_raw_len,
                    reason="recompressed stream not smaller than original",
                )
            )

    def _rewrite_instructions(
        self,
        ops: list[tuple[list[Any], pikepdf.Operator]],
        cropbox: tuple[float, float, float, float] | None,
    ) -> tuple[list[tuple[list[Any], pikepdf.Operator]], int]:
        out: list[tuple[list[Any], pikepdf.Operator]] = []
        ctm = _IDENTITY
        line_width = 1.0
        stack: list[tuple[tuple[float, float, float, float, float, float], float]] = []
        pending_path: list[tuple[list[Any], pikepdf.Operator]] = []
        pending_clip = False
        culled = 0

        coord_prec = self.config.coord_precision
        mat_prec = self.config.matrix_precision

        for operands, op in ops:
            name = str(op)

            # Apply numeric rounding
            if name in _COORD_ROUND_OPS:
                new_operands = [_round_num(x, coord_prec) for x in operands]
            elif name in _MATRIX_OPS and len(operands) == 6:
                new_operands = [
                    _round_num(operands[0], mat_prec),
                    _round_num(operands[1], mat_prec),
                    _round_num(operands[2], mat_prec),
                    _round_num(operands[3], mat_prec),
                    _round_num(operands[4], coord_prec),
                    _round_num(operands[5], coord_prec),
                ]
            else:
                new_operands = list(operands)

            if name == "q":
                if pending_path:
                    out.extend(pending_path)
                    pending_path.clear()
                    pending_clip = False
                stack.append((ctm, line_width))
                out.append((new_operands, op))
                continue
            if name == "Q":
                if pending_path:
                    out.extend(pending_path)
                    pending_path.clear()
                    pending_clip = False
                if stack:
                    ctm, line_width = stack.pop()
                out.append((new_operands, op))
                continue
            if name == "cm" and len(new_operands) == 6:
                m = tuple(_to_float(x) for x in new_operands)
                ctm = _mat_mul(m, ctm)  # type: ignore[arg-type]
                out.append((new_operands, op))
                continue
            if name == "w" and len(new_operands) == 1:
                line_width = _to_float(new_operands[0], 1.0)
                out.append((new_operands, op))
                continue

            if name in _PATH_BUILD_OPS:
                pending_path.append((new_operands, op))
                continue

            if name in _CLIP_OPS:
                pending_clip = True
                pending_path.append((new_operands, op))
                continue

            if name in _PATH_PAINT_OPS:
                if (
                    cropbox is not None
                    and not pending_clip
                    and pending_path
                    and name != "n"
                ):
                    pts = _extract_path_points(pending_path)
                    scale = max(math.hypot(ctm[0], ctm[1]), math.hypot(ctm[2], ctm[3]), 1.0)
                    margin = max(2.0, line_width * scale * 2.0)
                    if _is_bbox_disjoint(pts, ctm, cropbox, margin):
                        pending_path.clear()
                        pending_clip = False
                        culled += 1
                        continue
                out.extend(pending_path)
                pending_path.clear()
                pending_clip = False
                out.append((new_operands, op))
                continue

            if pending_path:
                out.extend(pending_path)
                pending_path.clear()
                pending_clip = False
            out.append((new_operands, op))

        if pending_path:
            out.extend(pending_path)

        return out, culled

