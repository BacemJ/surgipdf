"""Handler for unwrapping /ASCIIHexDecode and /ASCII85Decode stream wrappers."""

from __future__ import annotations

import base64
import binascii

import pikepdf

from surgipdf.objects.base import get_filter_chain, is_ascii_wrapped


def _decode_ascii_hex(raw: bytes) -> bytes:
    cleaned = bytearray()
    for b in raw:
        if b in b" \t\r\n\x00\x0c":
            continue
        if b == ord(">"):
            break
        cleaned.append(b)
    if len(cleaned) % 2 == 1:
        cleaned.append(ord("0"))
    return binascii.unhexlify(bytes(cleaned))


def _decode_ascii_85(raw: bytes) -> bytes:
    text = raw.strip()
    if text.endswith(b"~>"):
        text = text[:-2]
    return base64.a85decode(text, adobe=False, ignorechars=b" \t\r\n\x00\x0c")


def unwrap_ascii_stream(stream: pikepdf.Stream) -> tuple[bool, int, int]:
    """Strip leading ASCIIHexDecode / ASCII85Decode filters without decoding inner stream.

    Returns (changed, bytes_before, bytes_after).
    """
    filters = get_filter_chain(stream)
    if not is_ascii_wrapped(filters):
        raw_len = len(stream.read_raw_bytes())
        return False, raw_len, raw_len

    raw = stream.read_raw_bytes()
    before_len = len(raw)
    data = raw
    remaining = list(filters)

    # Decode DecodeParms array if aligned with filters
    dp = stream.get("/DecodeParms")
    dp_list: list[pikepdf.Object | None] | None = None
    if isinstance(dp, pikepdf.Array) and len(dp) == len(filters):
        dp_list = list(dp)

    while remaining and remaining[0] in ("/ASCIIHexDecode", "/ASCII85Decode"):
        wrapper = remaining.pop(0)
        if dp_list is not None:
            dp_list.pop(0)
        if wrapper == "/ASCIIHexDecode":
            data = _decode_ascii_hex(data)
        else:
            data = _decode_ascii_85(data)

    if len(remaining) == 0:
        stream.write(data)
        if "/Filter" in stream:
            del stream["/Filter"]
        if "/DecodeParms" in stream:
            del stream["/DecodeParms"]
    elif len(remaining) == 1:
        stream.write(data, filter=pikepdf.Name(remaining[0]))
        if dp_list is not None:
            if dp_list[0] is not None and not isinstance(dp_list[0], pikepdf.Null):
                stream["/DecodeParms"] = dp_list[0]
            elif "/DecodeParms" in stream:
                del stream["/DecodeParms"]
    else:
        stream.write(
            data, filter=pikepdf.Array([pikepdf.Name(f) for f in remaining])
        )
        if dp_list is not None:
            stream["/DecodeParms"] = pikepdf.Array(dp_list)

    after_len = len(stream.read_raw_bytes())
    return True, before_len, after_len


def unwrap_all_ascii_streams(pdf: pikepdf.Pdf) -> tuple[int, int, int]:
    """Stage 1 helper: unwrap all ASCIIHex/ASCII85 streams across the PDF."""
    count = 0
    bytes_before = 0
    bytes_after = 0
    for obj in pdf.objects:
        if not isinstance(obj, pikepdf.Stream):
            continue
        filters = get_filter_chain(obj)
        if not is_ascii_wrapped(filters):
            continue
        try:
            changed, b0, b1 = unwrap_ascii_stream(obj)
            if changed:
                count += 1
                bytes_before += b0
                bytes_after += b1
        except Exception:
            continue
    return count, bytes_before, bytes_after

