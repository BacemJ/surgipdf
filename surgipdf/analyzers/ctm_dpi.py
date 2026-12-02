"""Content stream CTM stack parser mapping every Image XObject to min rendered DPI."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

import pikepdf


def _to_float(val: Any, default: float = 0.0) -> float:
    if isinstance(val, (int, float, Decimal)):
        return float(val)
    return default


def _mat_mul(
    m1: tuple[float, float, float, float, float, float],
    m2: tuple[float, float, float, float, float, float],
) -> tuple[float, float, float, float, float, float]:
    """Multiply two 2D PDF affine matrices (row-vector convention: v' = v * m1 * m2)."""
    a1, b1, c1, d1, e1, f1 = m1
    a2, b2, c2, d2, e2, f2 = m2
    return (
        a1 * a2 + b1 * c2,
        a1 * b2 + b1 * d2,
        c1 * a2 + d1 * c2,
        c1 * b2 + d1 * d2,
        e1 * a2 + f1 * c2 + e2,
        e1 * b2 + f1 * d2 + f2,
    )


_IDENTITY: tuple[float, float, float, float, float, float] = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


@dataclass
class ImagePlacement:
    """Single rendered occurrence of an Image XObject on a page or inside a Form."""

    objgen: tuple[int, int]
    page_index: int
    width_px: int
    height_px: int
    width_in: float
    height_in: float
    dpi_x: float
    dpi_y: float
    effective_dpi: float


@dataclass
class CTMDpiResult:
    """Mapping from Image XObject objgen to placements and minimum rendered DPI."""

    placements: dict[tuple[int, int], list[ImagePlacement]] = field(default_factory=dict)
    min_dpi: dict[tuple[int, int], float] = field(default_factory=dict)
    smask_parent: dict[tuple[int, int], tuple[int, int]] = field(default_factory=dict)

    def get_min_dpi(self, objgen: tuple[int, int]) -> float | None:
        return self.min_dpi.get(objgen)


class CTMDpiMapper:
    """Walks all Page & Form XObject content streams tracking CTM to compute effective DPI."""

    def analyze(self, pdf: pikepdf.Pdf) -> CTMDpiResult:
        result = CTMDpiResult()

        for page_idx, page in enumerate(pdf.pages):
            resources = page.get("/Resources")
            try:
                instructions = pikepdf.parse_content_stream(page)
            except Exception:
                instructions = []
            self._walk_stream(
                instructions=instructions,
                resources=resources,
                initial_ctm=_IDENTITY,
                page_idx=page_idx,
                result=result,
                active_forms=set(),
            )
            # Also inspect Page Annotations /AP appearance streams
            annots = page.get("/Annots")
            if isinstance(annots, pikepdf.Array):
                for annot in annots:
                    self._walk_annotation(annot, page_idx, result)

        # Propagate parent min_dpi to /SMask objects so masks normalize alongside parents
        for obj in pdf.objects:
            if not isinstance(obj, pikepdf.Stream):
                continue
            if obj.get("/Subtype") != pikepdf.Name.Image:
                continue
            smask = obj.get("/SMask")
            if isinstance(smask, pikepdf.Stream):
                parent_og = obj.objgen
                smask_og = smask.objgen
                result.smask_parent[smask_og] = parent_og
                parent_dpi = result.min_dpi.get(parent_og)
                if parent_dpi is not None:
                    # Recompute SMask DPI using its own pixel dimensions over parent physical box
                    p_list = result.placements.get(parent_og)
                    if p_list:
                        sw = int(smask.get("/Width", 0))
                        sh = int(smask.get("/Height", 0))
                        if sw > 0 and sh > 0:
                            smask_dpis = [
                                max(sw / p.width_in, sh / p.height_in)
                                for p in p_list
                                if p.width_in > 0 and p.height_in > 0
                            ]
                            if smask_dpis:
                                sm_min = min(smask_dpis)
                                prev = result.min_dpi.get(smask_og)
                                result.min_dpi[smask_og] = (
                                    sm_min if prev is None else min(prev, sm_min)
                                )
        return result

    def _walk_annotation(
        self, annot: Any, page_idx: int, result: CTMDpiResult
    ) -> None:
        if not isinstance(annot, pikepdf.Dictionary):
            return
        ap = annot.get("/AP")
        if not isinstance(ap, pikepdf.Dictionary):
            return
        for key in ("/N", "/R", "/D"):
            entry = ap.get(key)
            if isinstance(entry, pikepdf.Stream):
                self._enter_form(entry, None, _IDENTITY, page_idx, result, set())
            elif isinstance(entry, pikepdf.Dictionary):
                for sub_val in entry.values():
                    if isinstance(sub_val, pikepdf.Stream):
                        self._enter_form(sub_val, None, _IDENTITY, page_idx, result, set())

    def _enter_form(
        self,
        form_stream: pikepdf.Stream,
        parent_resources: Any,
        ctm: tuple[float, float, float, float, float, float],
        page_idx: int,
        result: CTMDpiResult,
        active_forms: set[tuple[int, int]],
    ) -> None:
        og = form_stream.objgen
        if og != (0, 0) and og in active_forms:
            return
        next_active = active_forms | ({og} if og != (0, 0) else set())
        form_ctm = ctm
        matrix = form_stream.get("/Matrix")
        if isinstance(matrix, pikepdf.Array) and len(matrix) == 6:
            m_form = tuple(_to_float(x) for x in matrix)
            form_ctm = _mat_mul(m_form, ctm)  # type: ignore[arg-type]
        form_resources = form_stream.get("/Resources") or parent_resources
        try:
            ops = pikepdf.parse_content_stream(form_stream)
        except Exception:
            return
        self._walk_stream(ops, form_resources, form_ctm, page_idx, result, next_active)

    def _walk_stream(
        self,
        instructions: Any,
        resources: Any,
        initial_ctm: tuple[float, float, float, float, float, float],
        page_idx: int,
        result: CTMDpiResult,
        active_forms: set[tuple[int, int]],
    ) -> None:
        stack: list[tuple[float, float, float, float, float, float]] = []
        ctm = initial_ctm
        xobjects = (
            resources.get("/XObject")
            if isinstance(resources, pikepdf.Dictionary)
            else None
        )

        for operands, op in instructions:
            op_name = str(op)
            if op_name == "q":
                stack.append(ctm)
            elif op_name == "Q":
                if stack:
                    ctm = stack.pop()
            elif op_name == "cm" and len(operands) == 6:
                m = (
                    _to_float(operands[0]),
                    _to_float(operands[1]),
                    _to_float(operands[2]),
                    _to_float(operands[3]),
                    _to_float(operands[4]),
                    _to_float(operands[5]),
                )
                ctm = _mat_mul(m, ctm)
            elif op_name == "Do" and len(operands) == 1:
                if not isinstance(xobjects, pikepdf.Dictionary):
                    continue
                xobj = xobjects.get(operands[0])
                if not isinstance(xobj, pikepdf.Stream):
                    continue
                subtype = xobj.get("/Subtype")
                if subtype == pikepdf.Name.Image:
                    self._record_image(xobj, ctm, page_idx, result)
                elif subtype == pikepdf.Name.Form:
                    self._enter_form(xobj, resources, ctm, page_idx, result, active_forms)

    def _record_image(
        self,
        img_stream: pikepdf.Stream,
        ctm: tuple[float, float, float, float, float, float],
        page_idx: int,
        result: CTMDpiResult,
    ) -> None:
        w_px = int(img_stream.get("/Width", 0))
        h_px = int(img_stream.get("/Height", 0))
        if w_px <= 0 or h_px <= 0:
            return
        a, b, c, d, _, _ = ctm
        w_pt = math.hypot(a, b)
        h_pt = math.hypot(c, d)
        if w_pt <= 1e-6 or h_pt <= 1e-6:
            return
        w_in = w_pt / 72.0
        h_in = h_pt / 72.0
        dpi_x = w_px / w_in
        dpi_y = h_px / h_in
        eff_dpi = max(dpi_x, dpi_y)
        og = img_stream.objgen
        placement = ImagePlacement(
            objgen=og,
            page_index=page_idx,
            width_px=w_px,
            height_px=h_px,
            width_in=w_in,
            height_in=h_in,
            dpi_x=dpi_x,
            dpi_y=dpi_y,
            effective_dpi=eff_dpi,
        )
        result.placements.setdefault(og, []).append(placement)
        prev = result.min_dpi.get(og)
        result.min_dpi[og] = eff_dpi if prev is None else min(prev, eff_dpi)

