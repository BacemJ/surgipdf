"""Font subsetting (/FontFile2 TrueType & /FontFile3 CFF) and deduplication."""

from __future__ import annotations

import hashlib
import io
import logging
from typing import Any

import fontTools.subset
import fontTools.ttLib
import pikepdf

from surgipdf.codecs.flate_indexed import zopfli_compress
from surgipdf.config import CompressionConfig
from surgipdf.telemetry import ObjectEvent

# Suppress verbose fontTools subset drop notices
logging.getLogger("fontTools.subset").setLevel(logging.ERROR)
logging.getLogger("fontTools.ttLib").setLevel(logging.ERROR)


_WIN_ANSI_SPECIAL: dict[int, str] = {
    0x80: "Euro", 0x82: "quotesinglbase", 0x83: "florin", 0x84: "quotedblbase",
    0x85: "ellipsis", 0x86: "dagger", 0x87: "daggerdbl", 0x88: "circumflex",
    0x89: "perthousand", 0x8A: "Scaron", 0x8B: "guilsinglleft", 0x8C: "OE",
    0x8E: "Zcaron", 0x91: "quoteleft", 0x92: "quoteright", 0x93: "quotedblleft",
    0x94: "quotedblright", 0x95: "bullet", 0x96: "endash", 0x97: "emdash",
    0x98: "tilde", 0x99: "trademark", 0x9A: "scaron", 0x9B: "guilsinglright",
    0x9C: "oe", 0x9E: "zcaron", 0x9F: "Ydieresis",
}


class FontOptimizer:
    """Scans content streams for referenced glyphs, subsets embedded fonts, and merges duplicates."""

    def __init__(self, config: CompressionConfig) -> None:
        self.config = config

    def optimize(self, pdf: pikepdf.Pdf) -> list[ObjectEvent]:
        events: list[ObjectEvent] = []
        if not self.config.enable_font_subsetting:
            return events

        # Step 1: Collect raw byte codes / CIDs used per PDF font dictionary objgen
        used_codes: dict[tuple[int, int], set[bytes]] = {}
        self._collect_used_codes(pdf, used_codes)

        # Step 2: Deduplicate identical embedded font streams first
        font_streams_by_sha: dict[str, pikepdf.Stream] = {}
        seen_font_streams: set[tuple[int, int]] = set()
        subsetted_streams: set[tuple[int, int]] = set()

        for obj in pdf.objects:
            if not isinstance(obj, pikepdf.Dictionary):
                continue
            if obj.get("/Type") != pikepdf.Name.Font:
                continue

            subtype = str(obj.get("/Subtype", ""))
            if subtype == "/Type0":
                self._process_type0_font(
                    obj,
                    used_codes.get(obj.objgen, set()),
                    subsetted_streams,
                    events,
                )
            elif subtype in ("/TrueType", "/Type1", "/OpenType"):
                self._process_simple_font(
                    obj,
                    used_codes.get(obj.objgen, set()),
                    subsetted_streams,
                    events,
                )

        # Step 3: Global deduplication of identical FontFile streams across descriptors
        for obj in pdf.objects:
            if not isinstance(obj, pikepdf.Dictionary):
                continue
            if obj.get("/Type") != pikepdf.Name.FontDescriptor:
                continue
            for key in ("/FontFile", "/FontFile2", "/FontFile3"):
                fs = obj.get(key)
                if not isinstance(fs, pikepdf.Stream):
                    continue
                og = fs.objgen
                try:
                    raw = fs.read_bytes()
                except Exception:
                    continue
                sha = hashlib.sha256(raw).hexdigest()
                if sha in font_streams_by_sha and font_streams_by_sha[sha].objgen != og:
                    obj[key] = font_streams_by_sha[sha]
                    if og not in seen_font_streams:
                        seen_font_streams.add(og)
                        events.append(
                            ObjectEvent(
                                object_id=f"{og[0]}:{og[1]}",
                                category="font",
                                source_format=key.lstrip("/"),
                                target_codec="deduplicated",
                                decision="deduplicated",
                                bytes_before=len(fs.read_raw_bytes()),
                                bytes_after=0,
                                reason="identical font program deduplicated",
                            )
                        )
                else:
                    font_streams_by_sha[sha] = fs
                    seen_font_streams.add(og)

        return events

    def _collect_used_codes(
        self, pdf: pikepdf.Pdf, used_codes: dict[tuple[int, int], set[bytes]]
    ) -> None:
        visited_forms: set[tuple[int, int]] = set()
        for page in pdf.pages:
            self._scan_stream_for_text(
                page, page.get("/Resources"), used_codes, visited_forms
            )
            annots = page.get("/Annots")
            if isinstance(annots, pikepdf.Array):
                for annot in annots:
                    if not isinstance(annot, pikepdf.Dictionary):
                        continue
                    ap = annot.get("/AP")
                    if not isinstance(ap, pikepdf.Dictionary):
                        continue
                    for key in ("/N", "/R", "/D"):
                        entry = ap.get(key)
                        if isinstance(entry, pikepdf.Stream):
                            self._scan_stream_for_text(
                                entry, entry.get("/Resources"), used_codes, visited_forms
                            )

    def _scan_stream_for_text(
        self,
        stream_or_page: Any,
        resources: Any,
        used_codes: dict[tuple[int, int], set[bytes]],
        visited_forms: set[tuple[int, int]],
    ) -> None:
        try:
            ops = pikepdf.parse_content_stream(stream_or_page)
        except Exception:
            return

        fonts = (
            resources.get("/Font") if isinstance(resources, pikepdf.Dictionary) else None
        )
        xobjects = (
            resources.get("/XObject")
            if isinstance(resources, pikepdf.Dictionary)
            else None
        )
        current_font: pikepdf.Dictionary | None = None
        font_stack: list[pikepdf.Dictionary | None] = []

        for operands, op in ops:
            op_name = str(op)
            if op_name == "q":
                font_stack.append(current_font)
            elif op_name == "Q":
                if font_stack:
                    current_font = font_stack.pop()
            elif op_name == "Tf" and len(operands) >= 1:
                if isinstance(fonts, pikepdf.Dictionary):
                    fobj = fonts.get(operands[0])
                    current_font = fobj if isinstance(fobj, pikepdf.Dictionary) else None
            elif op_name in ("Tj", "'", '"') and len(operands) >= 1:
                if current_font is not None and isinstance(operands[-1], pikepdf.String):
                    used_codes.setdefault(current_font.objgen, set()).add(
                        bytes(operands[-1])
                    )
            elif op_name == "TJ" and len(operands) >= 1 and isinstance(operands[0], pikepdf.Array):
                if current_font is not None:
                    bucket = used_codes.setdefault(current_font.objgen, set())
                    for item in operands[0]:
                        if isinstance(item, pikepdf.String):
                            bucket.add(bytes(item))
            elif op_name == "Do" and len(operands) == 1:
                if isinstance(xobjects, pikepdf.Dictionary):
                    xobj = xobjects.get(operands[0])
                    if (
                        isinstance(xobj, pikepdf.Stream)
                        and xobj.get("/Subtype") == pikepdf.Name.Form
                    ):
                        og = xobj.objgen
                        if og not in visited_forms:
                            visited_forms.add(og)
                            self._scan_stream_for_text(
                                xobj,
                                xobj.get("/Resources") or resources,
                                used_codes,
                                visited_forms,
                            )

    def _process_type0_font(
        self,
        font_dict: pikepdf.Dictionary,
        raw_strings: set[bytes],
        subsetted_streams: set[tuple[int, int]],
        events: list[ObjectEvent],
    ) -> None:
        if not raw_strings:
            return
        encoding = str(font_dict.get("/Encoding", ""))
        if encoding not in ("/Identity-H", "/Identity-V"):
            return
        desc = font_dict.get("/DescendantFonts")
        if not isinstance(desc, pikepdf.Array) or len(desc) == 0:
            return
        cid_font = desc[0]
        if not isinstance(cid_font, pikepdf.Dictionary):
            return
        fd = cid_font.get("/FontDescriptor")
        if not isinstance(fd, pikepdf.Dictionary):
            return

        font_stream = fd.get("/FontFile2") or fd.get("/FontFile3")
        font_key = "/FontFile2" if "/FontFile2" in fd else "/FontFile3"
        if not isinstance(font_stream, pikepdf.Stream):
            return
        if font_stream.objgen in subsetted_streams:
            return
        subsetted_streams.add(font_stream.objgen)

        # Parse 2-byte big-endian CIDs
        used_cids: set[int] = set()
        for s in raw_strings:
            for i in range(0, len(s) - 1, 2):
                used_cids.add((s[i] << 8) | s[i + 1])

        cid_to_gid = cid_font.get("/CIDToGIDMap")
        used_gids = {0}
        if cid_to_gid is None or cid_to_gid == pikepdf.Name.Identity:
            used_gids.update(used_cids)
        elif isinstance(cid_to_gid, pikepdf.Stream):
            try:
                map_bytes = cid_to_gid.read_bytes()
                for cid in used_cids:
                    off = cid * 2
                    if off + 1 < len(map_bytes):
                        used_gids.add((map_bytes[off] << 8) | map_bytes[off + 1])
            except Exception:
                return
        else:
            return

        self._subset_sfnt_stream(font_stream, font_key, used_gids=used_gids, events=events)

    def _process_simple_font(
        self,
        font_dict: pikepdf.Dictionary,
        raw_strings: set[bytes],
        subsetted_streams: set[tuple[int, int]],
        events: list[ObjectEvent],
    ) -> None:
        if not raw_strings:
            return
        fd = font_dict.get("/FontDescriptor")
        if not isinstance(fd, pikepdf.Dictionary):
            return
        font_stream = fd.get("/FontFile2") or fd.get("/FontFile3")
        font_key = "/FontFile2" if "/FontFile2" in fd else "/FontFile3"
        if not isinstance(font_stream, pikepdf.Stream):
            return
        if font_stream.objgen in subsetted_streams:
            return
        subsetted_streams.add(font_stream.objgen)

        used_bytes = {b for s in raw_strings for b in s}
        if not used_bytes:
            return

        # Map byte codes via ToUnicode or WinAnsi + Differences to unicodes / glyph names
        unicodes, glyph_names = self._resolve_simple_font_glyphs(font_dict, used_bytes)
        if not unicodes and not glyph_names:
            return

        self._subset_sfnt_stream(
            font_stream,
            font_key,
            unicodes=unicodes,
            glyph_names=glyph_names,
            events=events,
        )

    def _resolve_simple_font_glyphs(
        self, font_dict: pikepdf.Dictionary, used_bytes: set[int]
    ) -> tuple[set[int], set[str]]:
        unicodes: set[int] = set()
        glyph_names: set[str] = {".notdef"}
        diffs: dict[int, str] = {}

        enc = font_dict.get("/Encoding")
        if isinstance(enc, pikepdf.Dictionary):
            diff_arr = enc.get("/Differences")
            if isinstance(diff_arr, pikepdf.Array):
                code = 0
                for item in diff_arr:
                    if isinstance(item, int):
                        code = item
                    elif isinstance(item, pikepdf.Name):
                        diffs[code] = str(item).lstrip("/")
                        code += 1

        # Parse simple ToUnicode bfchar/bfrange if present
        tounicode = font_dict.get("/ToUnicode")
        to_uni_map: dict[int, int] = {}
        if isinstance(tounicode, pikepdf.Stream):
            try:
                cmap_txt = tounicode.read_bytes().decode("latin1", errors="ignore")
                to_uni_map = _parse_simple_tounicode(cmap_txt)
            except Exception:
                pass

        for b in used_bytes:
            if b in diffs:
                glyph_names.add(diffs[b])
            if b in to_uni_map:
                unicodes.add(to_uni_map[b])
            elif 32 <= b <= 126 or 160 <= b <= 255:
                unicodes.add(b)
            elif b in _WIN_ANSI_SPECIAL:
                glyph_names.add(_WIN_ANSI_SPECIAL[b])

        return unicodes, glyph_names

    def _subset_sfnt_stream(
        self,
        font_stream: pikepdf.Stream,
        font_key: str,
        used_gids: set[int] | None = None,
        unicodes: set[int] | None = None,
        glyph_names: set[str] | None = None,
        events: list[ObjectEvent] | None = None,
    ) -> None:
        og = font_stream.objgen
        obj_id = f"{og[0]}:{og[1]}"
        raw_stream_len = len(font_stream.read_raw_bytes())
        try:
            raw_font = font_stream.read_bytes()
            tt = fontTools.ttLib.TTFont(io.BytesIO(raw_font))
        except Exception:
            return

        # Note: retain_gids=True preserves all CID->GID and simple font glyph mappings!
        opts = fontTools.subset.Options(
            retain_gids=True,
            drop_tables=[
                "DSIG", "hdmx", "VDMX", "LTSH", "PCLT", "kern",
                "GPOS", "GSUB", "GDEF", "name", "JSTF", "meta", "gasp",
            ],
            notdef_outline=True,
        )
        subsetter = fontTools.subset.Subsetter(options=opts)
        try:
            if used_gids is not None:
                max_gid = tt["maxp"].numGlyphs
                valid_gids = [g for g in used_gids if 0 <= g < max_gid]
                if not valid_gids:
                    return
                subsetter.populate(gids=valid_gids)
            else:
                subsetter.populate(
                    unicodes=list(unicodes or ()),
                    glyphs=list(glyph_names or ()),
                )
            subsetter.subset(tt)
            out_buf = io.BytesIO()
            tt.save(out_buf)
            sub_bytes = out_buf.getvalue()
        except Exception:
            return

        compressed = zopfli_compress(sub_bytes, iterations=self.config.zopfli_iterations)
        if len(compressed) < raw_stream_len:
            font_stream.write(compressed, filter=pikepdf.Name.FlateDecode)
            if "/Length1" in font_stream:
                font_stream["/Length1"] = len(sub_bytes)
            new_len = len(font_stream.read_raw_bytes())
            if events is not None:
                events.append(
                    ObjectEvent(
                        object_id=obj_id,
                        category="font",
                        source_format=font_key.lstrip("/"),
                        target_codec="fonttools-subset+zopfli",
                        decision="transformed",
                        bytes_before=raw_stream_len,
                        bytes_after=new_len,
                        reason="subsetted unused glyphs",
                    )
                )
        elif events is not None:
            events.append(
                ObjectEvent(
                    object_id=obj_id,
                    category="font",
                    source_format=font_key.lstrip("/"),
                    target_codec="skip",
                    decision="rolled_back",
                    bytes_before=raw_stream_len,
                    bytes_after=raw_stream_len,
                    reason="subset not smaller than original",
                )
            )


def _parse_simple_tounicode(cmap_txt: str) -> dict[int, int]:
    """Minimal parser for single-byte beginbfchar / beginbfrange CMap entries."""
    mapping: dict[int, int] = {}
    lines = cmap_txt.splitlines()
    mode = None
    for line in lines:
        s = line.strip()
        if "beginbfchar" in s:
            mode = "char"
            continue
        if "beginbfrange" in s:
            mode = "range"
            continue
        if "endbfchar" in s or "endbfrange" in s:
            mode = None
            continue
        if mode == "char" and s.startswith("<"):
            parts = s.replace(">", " ").replace("<", " ").split()
            if len(parts) >= 2:
                try:
                    mapping[int(parts[0], 16)] = int(parts[1], 16)
                except ValueError:
                    pass
        elif mode == "range" and s.startswith("<"):
            parts = s.replace(">", " ").replace("<", " ").split()
            if len(parts) >= 3:
                try:
                    start = int(parts[0], 16)
                    end = int(parts[1], 16)
                    dst = int(parts[2], 16)
                    if end - start <= 256:
                        for idx, c in enumerate(range(start, end + 1)):
                            mapping[c] = dst + idx
                except ValueError:
                    pass
    return mapping

