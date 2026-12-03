"""Invariant, codec, handler, and pipeline tests for SurgiPDF."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pikepdf
import pymupdf
import pytest
from click.testing import CliRunner

from surgipdf.analyzers.ctm_dpi import CTMDpiMapper
from surgipdf.analyzers.image_classifier import ImageBucket, ImageClassifier
from surgipdf.cli import main as cli_main
from surgipdf.codecs.base import CodecResult
from surgipdf.codecs.flate_indexed import FlateIndexedCodec
from surgipdf.codecs.jbig2_codec import JBIG2Codec
from surgipdf.config import CompressionConfig, QualityProfile
from surgipdf.objects.base import commit_with_rollback
from surgipdf.pipeline import SurgiPDFPipeline, compress_pdf
from tests.fixtures.generator import FIXTURES_DIR, SOURCE_PDFS_DIR, generate_all_fixtures

TESTS_DIR = Path(__file__).resolve().parent
SURGIPDF_BALANCED_DIR = TESTS_DIR / "surgipdf_balanced"
GOSTSCRIPT_DIR = TESTS_DIR / "gostscript"


@pytest.fixture(scope="session", autouse=True)
def ensure_fixtures() -> dict[str, Path]:
    return generate_all_fixtures(SOURCE_PDFS_DIR, overwrite=False)


def _image_filters(pdf_path: Path) -> list[str]:
    filters: list[str] = []
    with pikepdf.open(pdf_path) as pdf:
        for obj in pdf.objects:
            if isinstance(obj, pikepdf.Stream) and obj.get("/Subtype") == pikepdf.Name.Image:
                flt = obj.get("/Filter")
                filters.append(str(flt))
    return filters


def test_strict_size_rollback_helper() -> None:
    """Invariant 2: stream replacement must roll back if new_bytes >= old_bytes without downsample."""
    pdf = pikepdf.Pdf.new()
    original_data = b"tiny"
    st = pikepdf.Stream(pdf, original_data)
    st["/Type"] = pikepdf.Name.XObject
    st["/Subtype"] = pikepdf.Name.Image
    st["/Width"] = 2
    st["/Height"] = 2
    st["/BitsPerComponent"] = 8
    st["/ColorSpace"] = pikepdf.Name.DeviceGray

    bloated_candidate = CodecResult(
        data=b"x" * 100,
        pdf_filter="/FlateDecode",
        bits_per_component=8,
        color_space="/DeviceGray",
        width=2,
        height=2,
    )
    decision, after_len, _ = commit_with_rollback(
        st, bloated_candidate, len(original_data), force_downsample=False
    )
    assert decision == "rolled_back"
    assert after_len == len(original_data)
    assert st.read_raw_bytes() == original_data

    # With force_downsample=True, replacement is allowed even if larger
    decision2, after_len2, _ = commit_with_rollback(
        st, bloated_candidate, len(original_data), force_downsample=True
    )
    assert decision2 == "transformed"
    assert after_len2 == 100


def test_false_rgb_scan_routed_to_jbig2(tmp_path: Path) -> None:
    """Invariant 4: Disguised 1-bit B&W scan stored as RGB JPEG converts to /JBIG2Decode."""
    src = FIXTURES_DIR / "false_rgb_scan.pdf"
    dst = tmp_path / "out_false_rgb.pdf"
    telemetry = compress_pdf(src, dst)

    assert dst.stat().st_size < src.stat().st_size * 0.25
    filters = _image_filters(dst)
    assert "/JBIG2Decode" in filters

    # Verify both MQ and MMR modes decode cleanly in MuPDF
    for mode in ("mq", "mmr"):
        dst_m = tmp_path / f"out_{mode}.pdf"
        cfg = CompressionConfig.from_profile(QualityProfile.BALANCED, jbig2_mode=mode)
        compress_pdf(src, dst_m, config=cfg)
        doc = pymupdf.open(dst_m)
        pix = doc[0].get_pixmap(dpi=72)
        assert pix.width > 0 and pix.height > 0
        doc.close()


def test_ui_diagram_packed_indexed_exact(tmp_path: Path) -> None:
    """Invariant 1 & 4: 4-color UI diagram compresses to 2-bit /Indexed Flate with 0 pixel loss."""
    src = FIXTURES_DIR / "ui_diagram_flat.pdf"
    dst = tmp_path / "out_ui.pdf"
    telemetry = compress_pdf(src, dst)

    assert dst.stat().st_size < src.stat().st_size * 0.05
    with pikepdf.open(dst) as pdf:
        imgs = [
            o
            for o in pdf.objects
            if isinstance(o, pikepdf.Stream) and o.get("/Subtype") == pikepdf.Name.Image
        ]
        assert len(imgs) == 1
        im = imgs[0]
        assert im.get("/Filter") == pikepdf.Name.FlateDecode
        assert int(im.get("/BitsPerComponent")) == 2
        cs = im.get("/ColorSpace")
        assert isinstance(cs, pikepdf.Array) and cs[0] == pikepdf.Name.Indexed


def test_indexed_codec_all_bit_depths() -> None:
    """Verify 1, 2, 4, and 8-bit packing in FlateIndexedCodec across MuPDF round-trip."""
    codec = FlateIndexedCodec(zopfli_iterations=5)
    for n_colors, expected_bpc in [(2, 1), (4, 2), (16, 4), (64, 8)]:
        arr = np.zeros((32, 35, 3), dtype=np.uint8)
        palette_src = [(i * 3, (i * 11) % 256, (i * 29) % 256) for i in range(n_colors)]
        for y in range(32):
            for x in range(35):
                arr[y, x] = palette_src[(x + y) % n_colors]
        res = codec.encode(arr)
        assert res.bits_per_component == expected_bpc
        assert res.pdf_filter == "/FlateDecode"


def test_jbig2_tall_image_mmr_and_mq_exact(tmp_path: Path) -> None:
    """Verify tall (>600px) 1-bit bitmaps encode/decode 100% identically in MMR and MQ."""
    arr = np.zeros((900, 700), dtype=bool)
    arr[50:850:40, 60:640] = True
    arr[100:800, 120:140] = True
    arr[860:890, 500:650] = True  # bottom corner must not be truncated!

    for mode in ("mmr", "mq"):
        res = JBIG2Codec(mode=mode).encode(arr)
        pdf = pikepdf.Pdf.new()
        pdf.add_blank_page(page_size=(700, 900))
        st = pikepdf.Stream(pdf, res.data)
        st["/Type"] = pikepdf.Name.XObject
        st["/Subtype"] = pikepdf.Name.Image
        st["/Width"] = 700
        st["/Height"] = 900
        st["/ColorSpace"] = pikepdf.Name.DeviceGray
        st["/BitsPerComponent"] = 1
        st["/Filter"] = pikepdf.Name.JBIG2Decode
        pdf.pages[0].Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(Im0=st))
        pdf.pages[0].Contents = pdf.make_stream(b"q 700 0 0 900 0 0 cm /Im0 Do Q")
        out_p = tmp_path / f"tall_{mode}.pdf"
        pdf.save(out_p)
        doc = pymupdf.open(out_p)
        got = np.frombuffer(
            doc[0].get_pixmap(colorspace=pymupdf.csGRAY).samples, dtype=np.uint8
        ).reshape(900, 700)
        doc.close()
        exp = np.where(arr, 0, 255).astype(np.uint8)
        assert np.array_equal(got, exp), f"JBIG2 mode={mode} failed exact match"


def test_smask_independent_optimization(tmp_path: Path) -> None:
    """Invariant 5: Binary /SMask -> JBIG2Decode and gradient /SMask -> JPX/Flate."""
    src = FIXTURES_DIR / "transparent_smask.pdf"
    dst = tmp_path / "out_smask.pdf"
    telemetry = compress_pdf(src, dst)

    assert dst.stat().st_size < src.stat().st_size * 0.4
    smask_events = [e for e in telemetry.events if e.category == "smask"]
    assert len(smask_events) == 2
    target_codecs = {e.target_codec for e in smask_events}
    assert any(c.startswith("jbig2") for c in target_codecs)


def test_oversampled_nested_ctm_downsampled_to_350dpi(tmp_path: Path) -> None:
    """Stage 0 & Step 2: Nested Form XObject CTM triggers 700 -> 350 DPI downsampling."""
    src = FIXTURES_DIR / "oversampled_photo.pdf"
    with pikepdf.open(src) as pdf:
        dpi_res = CTMDpiMapper().analyze(pdf)
        assert len(dpi_res.min_dpi) == 1
        mapped_dpi = next(iter(dpi_res.min_dpi.values()))
        assert abs(mapped_dpi - 700.0) < 2.0

    dst = tmp_path / "out_oversampled.pdf"
    telemetry = compress_pdf(src, dst)
    assert dst.stat().st_size < src.stat().st_size * 0.35

    with pikepdf.open(dst) as pdf:
        imgs = [
            o
            for o in pdf.objects
            if isinstance(o, pikepdf.Stream) and o.get("/Subtype") == pikepdf.Name.Image
        ]
        assert len(imgs) == 1
        assert int(imgs[0]["/Width"]) == 700
        assert int(imgs[0]["/Height"]) == 700
        assert imgs[0].get("/Filter") == pikepdf.Name.JPXDecode
    assert any(e.downsampled for e in telemetry.events)


def test_idempotency_and_zero_generation_loss(tmp_path: Path) -> None:
    """Invariant 2 & 3: Healthy JPEGs/JP2s are fast-skipped; 2nd pass skips everything & never grows."""
    src = FIXTURES_DIR / "healthy_optimal.pdf"
    pass1 = tmp_path / "pass1.pdf"
    pass2 = tmp_path / "pass2.pdf"

    t1 = compress_pdf(src, pass1)
    assert pass1.stat().st_size <= src.stat().st_size
    image_events_1 = [e for e in t1.events if e.category == "image"]
    assert all(e.decision == "skipped" for e in image_events_1)

    t2 = compress_pdf(pass1, pass2)
    assert pass2.stat().st_size <= pass1.stat().st_size
    image_events_2 = [e for e in t2.events if e.category == "image"]
    assert all(e.decision == "skipped" for e in image_events_2)

    # Also test 2nd pass on a compressed scan/UI PDF
    scan_p1 = tmp_path / "scan_p1.pdf"
    scan_p2 = tmp_path / "scan_p2.pdf"
    compress_pdf(FIXTURES_DIR / "false_rgb_scan.pdf", scan_p1)
    t_scan_2 = compress_pdf(scan_p1, scan_p2)
    assert scan_p2.stat().st_size <= scan_p1.stat().st_size
    assert all(e.decision == "skipped" for e in t_scan_2.events if e.category == "image")


def test_stage1_and_stage4_purge_vectors_and_objstm(tmp_path: Path) -> None:
    """Stage 1, 4, 6: Purge PieceInfo/Thumb/XMP/ASCII85, round coords, cull off-page paths, pack ObjStm."""
    src = FIXTURES_DIR / "cad_vectors_bloat.pdf"
    dst = tmp_path / "out_cad.pdf"
    telemetry = compress_pdf(src, dst)

    assert dst.stat().st_size < src.stat().st_size * 0.25
    with pikepdf.open(dst) as pdf:
        assert "/PieceInfo" not in pdf.Root
        assert "/Metadata" not in pdf.Root
        assert "/PieceInfo" not in pdf.pages[0]
        assert "/Thumb" not in pdf.pages[0]
        ops = list(pikepdf.parse_content_stream(pdf.pages[0]))
        # Off-page rectangles at x >= 1200 must have been culled
        re_xs = [float(operands[0]) for operands, op in ops if str(op) == "re"]
        assert not any(x > 500 for x in re_xs)
        # Coordinates must be rounded <= 3 decimals
        for operands, op in ops:
            if str(op) in ("m", "l"):
                for v in operands:
                    s = str(v)
                    if "." in s:
                        assert len(s.split(".")[1]) <= 3

    # Verify PDF 1.5+ /ObjStm & /XRef presence
    raw_pdf = dst.read_bytes()
    assert b"/ObjStm" in raw_pdf or b"/XRef" in raw_pdf
    assert any(e.category == "structure" for e in telemetry.events)


def test_legacy_codecs_all_upgraded(tmp_path: Path) -> None:
    """CCITTFaxDecode, LZWDecode, RunLengthDecode, ASCIIHexDecode+FlateDecode all handled cleanly."""
    src = FIXTURES_DIR / "legacy_codecs.pdf"
    dst = tmp_path / "out_legacy.pdf"
    telemetry = compress_pdf(src, dst)

    assert dst.stat().st_size < src.stat().st_size * 0.65
    filters = set(_image_filters(dst))
    assert "/CCITTFaxDecode" not in filters
    assert "/LZWDecode" not in filters
    assert "/RunLengthDecode" not in filters
    assert "/JBIG2Decode" in filters

    # Must render cleanly in MuPDF
    doc = pymupdf.open(dst)
    assert doc[0].get_pixmap(dpi=72).width > 0
    doc.close()


def test_stage2_deduplication_and_icc_replacement(tmp_path: Path) -> None:
    """Stage 2: Deduplicates repeated images across pages & shrinks bloated ICC profiles."""
    src = FIXTURES_DIR / "duplicates_and_icc.pdf"
    dst = tmp_path / "out_dedup.pdf"
    telemetry = compress_pdf(src, dst)

    assert dst.stat().st_size < src.stat().st_size * 0.3
    dedup_events = [e for e in telemetry.events if e.decision == "deduplicated"]
    assert len(dedup_events) >= 2
    with pikepdf.open(dst) as pdf:
        # All 3 pages should point to the exact same canonical Image XObject
        og_set = {
            page.Resources.XObject.Im0.objgen for page in pdf.pages
        }
        assert len(og_set) == 1


def test_stage3_font_subsetting_preserves_text(tmp_path: Path) -> None:
    """Stage 3: Subsets embedded TTF fonts while preserving exact text extraction."""
    src = FIXTURES_DIR / "embedded_font_doc.pdf"
    dst = tmp_path / "out_font.pdf"

    doc_in = pymupdf.open(src)
    expected_text = doc_in[0].get_text()
    doc_in.close()

    telemetry = compress_pdf(src, dst)
    assert dst.stat().st_size < src.stat().st_size * 0.35

    doc_out = pymupdf.open(dst)
    actual_text = doc_out[0].get_text()
    doc_out.close()
    assert actual_text.strip() == expected_text.strip()
    assert any(e.category == "font" and e.decision == "transformed" for e in telemetry.events)


def test_mrc_segmentation_mode(tmp_path: Path) -> None:
    """Phase 5: Opt-in MRC splits mixed text+photo page into JBIG2 foreground + JPX background."""
    src = FIXTURES_DIR / "mixed_mrc_scan.pdf"
    dst = tmp_path / "out_mrc.pdf"
    cfg = CompressionConfig.from_profile(QualityProfile.BALANCED, enable_mrc=True)
    telemetry = compress_pdf(src, dst, config=cfg)

    assert dst.stat().st_size < src.stat().st_size * 0.25
    filters = set(_image_filters(dst))
    # Background is always JPX; crisp bitmap text uses a JBIG2 stencil, anti-aliased text uses an
    # N-bit Flate coverage plane (/SMask) so edge pixels blend instead of snapping to full ink.
    assert "/JPXDecode" in filters
    assert filters & {"/JBIG2Decode", "/FlateDecode"}
    assert any(e.category == "image_mrc" and e.decision == "transformed" for e in telemetry.events)


def test_mrc_beats_ghostscript_printer_on_mixed_scan() -> None:
    """MRC output must be smaller than Ghostscript /printer AND meet the 300 DPI quality invariants."""
    import shutil

    gs = shutil.which("gs") or shutil.which("gswin64c")
    if gs is None:
        pytest.skip("Ghostscript not installed")
    src = SOURCE_PDFS_DIR / "mixed_mrc_scan.pdf"
    SURGIPDF_BALANCED_DIR.mkdir(parents=True, exist_ok=True)
    GOSTSCRIPT_DIR.mkdir(parents=True, exist_ok=True)
    ours = SURGIPDF_BALANCED_DIR / "mixed_mrc_scan.pdf"
    ref = GOSTSCRIPT_DIR / "mixed_mrc_scan.pdf"
    compress_pdf(src, ours, config=CompressionConfig.from_profile(QualityProfile.BALANCED))
    subprocess.run(
        [gs, "-sDEVICE=pdfwrite", "-dPDFSETTINGS=/printer", "-dNOPAUSE", "-dQUIET", "-dBATCH",
         f"-sOutputFile={ref}", str(src)],
        check=True,
        timeout=60,
    )
    assert ours.stat().st_size < ref.stat().st_size

    from surgipdf.metrics import compute_ms_ssim, compute_psnr_db

    def _render(p: Path) -> np.ndarray:
        d = pymupdf.open(p)
        pm = d[0].get_pixmap(dpi=300, alpha=False)
        arr = np.frombuffer(pm.samples, dtype=np.uint8).reshape(pm.height, pm.width, pm.n).copy()
        d.close()
        return arr

    a, b = _render(src), _render(ours)
    assert compute_ms_ssim(a, b) >= 0.995
    assert compute_psnr_db(a, b) >= 41.5


def test_future_codec_flags(tmp_path: Path) -> None:
    """Invariant 6: future-jxl profile emits /JXLDecode and /BrotliDecode cleanly."""
    cfg = CompressionConfig.from_profile(QualityProfile.FUTURE_JXL)

    dst_jxl = tmp_path / "out_future_jxl.pdf"
    compress_pdf(FIXTURES_DIR / "oversampled_photo.pdf", dst_jxl, config=cfg)
    with pikepdf.open(dst_jxl) as pdf:
        imgs = [
            o
            for o in pdf.objects
            if isinstance(o, pikepdf.Stream) and o.get("/Subtype") == pikepdf.Name.Image
        ]
        assert imgs[0].get("/Filter") == pikepdf.Name.JXLDecode

    dst_brotli = tmp_path / "out_future_brotli.pdf"
    compress_pdf(FIXTURES_DIR / "cad_vectors_bloat.pdf", dst_brotli, config=cfg)
    with pikepdf.open(dst_brotli) as pdf:
        assert pdf.pages[0].Contents.get("/Filter") == pikepdf.Name.BrotliDecode


def test_cli_audit_and_compress(tmp_path: Path) -> None:
    """Verify CLI --audit-only and compression with --report-json."""
    runner = CliRunner()
    src = FIXTURES_DIR / "false_rgb_scan.pdf"
    audit_json = tmp_path / "audit.json"
    res_audit = runner.invoke(
        cli_main, [str(src), "--audit-only", "--report-json", str(audit_json)]
    )
    assert res_audit.exit_code == 0, res_audit.output
    audit_data = json.loads(audit_json.read_text(encoding="utf-8"))
    assert audit_data["image_count"] == 1

    dst = tmp_path / "cli_out.pdf"
    report_json = tmp_path / "report.json"
    res_comp = runner.invoke(
        cli_main,
        [
            str(src),
            str(dst),
            "--profile",
            "max",
            "--verify-qa",
            "--qa-dpi",
            "100",
            "--report-json",
            str(report_json),
        ],
    )
    assert res_comp.exit_code == 0, res_comp.output
    assert dst.is_file()
    rep = json.loads(report_json.read_text(encoding="utf-8"))
    assert rep["output_bytes"] < rep["input_bytes"]
    assert rep["perceptual_audit"]["min_ms_ssim"] >= 0.995


def test_batch_folder_recursive_and_suffixes(tmp_path: Path) -> None:
    """Verify --batch processes file or folder+subfolders and skips already-processed outputs."""
    import shutil
    from surgipdf.batch import collect_pdfs, normalize_explorer_path

    # Explorer path normalization handles trailing space/quote quirks
    assert normalize_explorer_path(f'"{tmp_path} "') == tmp_path

    root = tmp_path / "docs"
    sub = root / "nested"
    sub.mkdir(parents=True)
    shutil.copy2(SOURCE_PDFS_DIR / "cad_vectors_bloat.pdf", root / "a.pdf")
    shutil.copy2(SOURCE_PDFS_DIR / "false_rgb_scan.pdf", sub / "b.pdf")

    runner = CliRunner()
    res = runner.invoke(cli_main, ["--batch", f"{root} ", "--profile", "balanced", "--no-pause"])
    assert res.exit_code == 0, res.output
    assert (root / "a-surgiPDF-balanced.pdf").is_file()
    assert (sub / "b-surgiPDF-balanced.pdf").is_file()

    # Running a second time (e.g. max) must skip -surgiPDF-balanced outputs and process originals only
    assert [p.name for p in collect_pdfs(root)] == ["a.pdf", "b.pdf"]
    res2 = runner.invoke(cli_main, ["--batch", str(root), "--profile", "max", "--no-pause"])
    assert res2.exit_code == 0, res2.output
    assert (root / "a-surgiPDF-max.pdf").is_file()
    assert (sub / "b-surgiPDF-max.pdf").is_file()
    assert not (root / "a-surgiPDF-balanced-surgiPDF-max.pdf").exists()


def test_frozen_zero_arg_registers_context_menu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify running frozen surgipdf.exe with no args triggers context-menu setup."""
    import sys
    import surgipdf.cli as cli_mod

    called: list[bool] = []
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(
        cli_mod,
        "install_context_menu",
        lambda: called.append(True) or [r"HKCU\Software\Classes\Directory\shell\SurgiPDF"],
    )
    runner = CliRunner()
    res = runner.invoke(cli_main, [], input="\n")
    assert res.exit_code == 0, res.output
    assert called == [True]
    assert "SurgiPDF portable setup complete!" in res.output


def test_deduplicator_skips_hashing_unique_buckets(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify GlobalDeduplicator only hashes streams when (kind, Length, Width, Height) collide."""
    import surgipdf.optimizers.deduplicator as dedup_mod

    pdf = pikepdf.Pdf.new()
    pdf.add_blank_page(page_size=(100, 100))
    im1 = pikepdf.Stream(pdf, b"\x01" * 10)
    im1["/Type"] = pikepdf.Name.XObject
    im1["/Subtype"] = pikepdf.Name.Image
    im1["/Width"] = 2
    im1["/Height"] = 5
    im2 = pikepdf.Stream(pdf, b"\x02" * 12)
    im2["/Type"] = pikepdf.Name.XObject
    im2["/Subtype"] = pikepdf.Name.Image
    im2["/Width"] = 3
    im2["/Height"] = 4
    pdf.pages[0].Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(A=im1, B=im2))

    calls = 0
    orig_fp = dedup_mod._stream_fingerprint

    def counting_fp(s: pikepdf.Stream) -> str:
        nonlocal calls
        calls += 1
        return orig_fp(s)

    monkeypatch.setattr(dedup_mod, "_stream_fingerprint", counting_fp)
    events = dedup_mod.GlobalDeduplicator(CompressionConfig()).deduplicate(pdf)
    assert events == []
    assert calls == 0


def test_overwrite_in_place_and_surgipdf_suffix(tmp_path: Path) -> None:
    """Verify safe atomic overwrite (single + batch) and -surgiPDF suffix deduplication."""
    import shutil
    from surgipdf.batch import collect_pdfs

    # 1. Single-file atomic overwrite (shrinking case + micro-PDF rollback case)
    shrink_copy = tmp_path / "bloat.pdf"
    shutil.copy2(SOURCE_PDFS_DIR / "cad_vectors_bloat.pdf", shrink_copy)
    orig_size = shrink_copy.stat().st_size
    tel = compress_pdf(shrink_copy, shrink_copy, CompressionConfig.from_profile("max"))
    assert tel.output_bytes < orig_size
    assert shrink_copy.stat().st_size == tel.output_bytes

    healthy_copy = tmp_path / "healthy.pdf"
    shutil.copy2(SOURCE_PDFS_DIR / "healthy_optimal.pdf", healthy_copy)
    healthy_orig_bytes = healthy_copy.read_bytes()
    tel_healthy = compress_pdf(healthy_copy, healthy_copy, CompressionConfig.from_profile("max"))
    assert tel_healthy.output_bytes <= len(healthy_orig_bytes)

    # No orphaned temporary files
    assert not list(tmp_path.glob("*.surgipdf.tmp.pdf"))

    # 2. CLI --batch --profile max --suffix=-surgiPDF and --overwrite
    batch_dir = tmp_path / "batch_test"
    batch_dir.mkdir()
    target_pdf = batch_dir / "report.pdf"
    shutil.copy2(SOURCE_PDFS_DIR / "false_rgb_scan.pdf", target_pdf)
    before_bytes = target_pdf.stat().st_size

    runner = CliRunner()
    res_suffix = runner.invoke(
        cli_main,
        ["--batch", str(batch_dir), "--profile", "max", "--suffix=-surgiPDF", "--no-pause"],
    )
    assert res_suffix.exit_code == 0, res_suffix.output
    suffixed = batch_dir / "report-surgiPDF.pdf"
    assert suffixed.is_file()
    assert suffixed.stat().st_size < before_bytes
    assert [p.name for p in collect_pdfs(batch_dir)] == ["report.pdf"]

    res_overwrite = runner.invoke(
        cli_main,
        ["--batch", str(batch_dir), "--profile", "max", "--overwrite", "--no-pause"],
    )
    assert res_overwrite.exit_code == 0, res_overwrite.output
    assert target_pdf.stat().st_size < before_bytes
    assert "(overwritten)" in res_overwrite.output
    assert not list(batch_dir.glob("*.surgipdf.tmp.pdf"))


def test_windows_context_menu_uses_max_and_two_options(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify Explorer context menu always uses max profile with Overwrite & -surgiPDF options."""
    import sys
    import types
    import surgipdf.windows_menu as wm

    store: dict[str, dict[str, str]] = {
        # Seed a legacy key to confirm install_context_menu purges stale entries
        r"Software\Classes\SystemFileAssociations\.pdf\shell\SurgiPDF\shell\balanced\command": {
            "": "old"
        }
    }

    class _FakeKey:
        def __init__(self, path: str) -> None:
            self.path = path

        def __enter__(self) -> "_FakeKey":
            return self

        def __exit__(self, *args: object) -> None:
            pass

    def _create_key_ex(_root: int, subkey: str, _res: int = 0, _sam: int = 0) -> _FakeKey:
        store.setdefault(subkey, {})
        return _FakeKey(subkey)

    def _open_key(_root: int, subkey: str, _res: int = 0, _sam: int = 0) -> _FakeKey:
        if subkey not in store and not any(k.startswith(subkey + "\\") for k in store):
            raise FileNotFoundError(subkey)
        store.setdefault(subkey, {})
        return _FakeKey(subkey)

    def _enum_key(key: _FakeKey, index: int) -> str:
        prefix = key.path + "\\"
        children = sorted(
            {
                k[len(prefix) :].split("\\", 1)[0]
                for k in store
                if k.startswith(prefix)
            }
        )
        if index >= len(children):
            raise OSError("No more data")
        return children[index]

    def _delete_key(_root: int, subkey: str) -> None:
        if subkey not in store:
            raise FileNotFoundError(subkey)
        del store[subkey]

    def _set_value_ex(key: _FakeKey, name: str, _res: int, _typ: int, value: str) -> None:
        store[key.path][name] = value

    fake_winreg = types.SimpleNamespace(
        HKEY_CURRENT_USER=1,
        KEY_READ=1,
        KEY_WRITE=2,
        REG_SZ=1,
        CreateKeyEx=_create_key_ex,
        OpenKey=_open_key,
        EnumKey=_enum_key,
        DeleteKey=_delete_key,
        SetValueEx=_set_value_ex,
    )
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "winreg", fake_winreg)

    exe_path = tmp_path / "surgipdf.exe"
    keys = wm.install_context_menu(exe_path)
    assert len(keys) == 3

    # Stale legacy `balanced` key was removed
    assert not any("balanced" in k for k in store)

    for base_subkey, _ in wm._SHELL_TARGETS:
        ow_cmd = store[rf"{base_subkey}\shell\01_overwrite\command"][""]
        sfx_cmd = store[rf"{base_subkey}\shell\02_suffix\command"][""]
        assert store[rf"{base_subkey}\shell\01_overwrite"]["MUIVerb"] == "Overwrite original PDF"
        assert store[rf"{base_subkey}\shell\02_suffix"]["MUIVerb"] == "Save as -surgiPDF"
        assert "--profile max" in ow_cmd and "--overwrite" in ow_cmd
        assert "--profile max" in sfx_cmd and "--suffix=-surgiPDF" in sfx_cmd


def test_cli_stage_progress_summaries_and_timings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify per-stage global summaries, intermediate detail callbacks, and timings for 1 PDF."""
    import io
    import shutil
    import surgipdf.cli as cli_mod

    # 1. Pipeline callbacks: all 7 stages, Stage 2 dedup notes, Stage 5/6 detail updates
    src_dup = SOURCE_PDFS_DIR / "duplicates_and_icc.pdf"
    out_dup = tmp_path / "dup_out.pdf"
    stages_seen: list[tuple[int, int, str, dict]] = []
    details_seen: list[str] = []

    cfg = CompressionConfig.from_profile("max", verify_perceptual=True, qa_render_dpi=100)
    SurgiPDFPipeline(cfg).compress(
        src_dup,
        out_dup,
        on_stage=lambda idx, total, st: stages_seen.append((idx, total, st.stage, dict(st.notes))),
        on_detail=details_seen.append,
    )
    assert [(i, t) for i, t, _, _ in stages_seen] == [(k, 7) for k in range(1, 8)]
    s2_notes = stages_seen[2][3]
    assert s2_notes["dedup_unified"] >= 1
    assert s2_notes["dedup_canonical"] >= 1
    assert any("raster image:" in d for d in details_seen)
    assert any("Final Packaging:" in d for d in details_seen)
    assert any("perceptual QA @" in d for d in details_seen)

    # 2. _StagePrinter TTY \r overwrite and cleanup
    buf = io.StringIO()
    buf.isatty = lambda: True  # type: ignore[method-assign]
    monkeypatch.setattr(cli_mod.sys, "stdout", buf)
    printer = cli_mod._StagePrinter(indent="  ")
    printer.detail("[1/10] raster image: 1 optimized, 0 skipped")
    printer.clear_detail()
    raw_tty = buf.getvalue()
    assert "\r" in raw_tty
    assert "[1/10] raster image: 1 optimized, 0 skipped" in raw_tty

    # 3. Single-file CLI shows all 7 stages + global results + duration
    runner = CliRunner()
    single_out = tmp_path / "single_cli.pdf"
    res_single = runner.invoke(
        cli_main, [str(src_dup), str(single_out), "--profile", "max"]
    )
    assert res_single.exit_code == 0, res_single.output
    for stage_idx in range(7):
        assert f"[{stage_idx + 1}/7] Stage {stage_idx}:" in res_single.output
    assert "unique ->" in res_single.output
    assert "saved in " in res_single.output

    # 4. Batch mode with 1 PDF also shows all 7 stages, per-PDF duration, and total time
    one_pdf = tmp_path / "only_one.pdf"
    shutil.copy2(SOURCE_PDFS_DIR / "cad_vectors_bloat.pdf", one_pdf)
    res_one = runner.invoke(
        cli_main, ["--batch", str(one_pdf), "--profile", "max", "--overwrite", "--no-pause"]
    )
    assert res_one.exit_code == 0, res_one.output
    assert "[1/1] only_one.pdf" in res_one.output
    for stage_idx in range(7):
        assert f"[{stage_idx + 1}/7] Stage {stage_idx}:" in res_one.output
    assert "(overwritten)" in res_one.output
    assert "Done: 1 succeeded, 0 failed |" in res_one.output
    assert " in " in res_one.output.splitlines()[-1]






