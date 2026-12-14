"""Streaming readers for classic pcap and pcapng (no external dependency).

``read_packets(path)`` yields ``(ts, data, linktype, orig_len)`` one packet at a
time, so a capture is never held in memory. pcapng files with several
interfaces are handled per packet (each interface has its own link type and
timestamp resolution)."""
from __future__ import annotations

import struct
from pathlib import Path
from typing import Iterator

_PCAP_MAGICS = {
    b'\xd4\xc3\xb2\xa1': ('<', 1e-6), b'\xa1\xb2\xc3\xd4': ('>', 1e-6),
    b'\x4d\x3c\xb2\xa1': ('<', 1e-9), b'\xa1\xb2\x3c\x4d': ('>', 1e-9),
}
_PCAPNG_MAGIC = b'\x0a\x0d\x0d\x0a'


def detect_format(path: str | Path) -> str:
    with open(path, 'rb') as f:
        magic = f.read(4)
    if magic in _PCAP_MAGICS:
        return 'pcap'
    if magic == _PCAPNG_MAGIC:
        return 'pcapng'
    return 'unknown'


def read_packets(path: str | Path) -> Iterator[tuple[float, bytes, int, int]]:
    fmt = detect_format(path)
    if fmt == 'pcap':
        yield from _read_pcap(path)
    elif fmt == 'pcapng':
        yield from _read_pcapng(path)
    else:
        raise ValueError(f'{path}: not a pcap/pcapng file')


def _read_pcap(path) -> Iterator[tuple[float, bytes, int, int]]:
    with open(path, 'rb', buffering=1 << 20) as f:
        hdr = f.read(24)
        end, frac = _PCAP_MAGICS[hdr[:4]]
        linktype = struct.unpack(end + 'I', hdr[20:24])[0] & 0x0FFFFFFF
        rec = struct.Struct(end + 'IIII')
        while True:
            h = f.read(16)
            if len(h) < 16:
                return
            sec, sub, incl, orig = rec.unpack(h)
            data = f.read(incl)
            if len(data) < incl:
                return                       # truncated final record
            yield sec + sub * frac, data, linktype, orig


def _options(body: bytes, off: int, end: str) -> Iterator[tuple[int, bytes]]:
    while off + 4 <= len(body):
        code, ln = struct.unpack_from(end + 'HH', body, off)
        if code == 0:
            return
        yield code, body[off + 4: off + 4 + ln]
        off += 4 + ((ln + 3) & ~3)


def _read_pcapng(path) -> Iterator[tuple[float, bytes, int, int]]:
    end = '<'
    ifaces: list[tuple[int, float, float]] = []      # (linktype, ts_unit, ts_offset)
    with open(path, 'rb', buffering=1 << 20) as f:
        while True:
            h = f.read(8)
            if len(h) < 8:
                return
            btype = struct.unpack('<I', h[:4])[0]
            if btype == 0x0A0D0D0A:                  # section header: fixes the byte order
                bom = f.read(4)
                end = '<' if bom == b'\x4d\x3c\x2b\x1a' else '>'
                total = struct.unpack(end + 'I', h[4:8])[0]
                f.read(total - 12)
                ifaces = []
                continue
            btype, total = struct.unpack(end + 'II', h)
            if total < 12:
                return
            body = f.read(total - 12)
            f.read(4)
            if len(body) < total - 12:
                return
            if btype == 1:                           # interface description
                linktype = struct.unpack_from(end + 'H', body, 0)[0]
                unit, offset = 1e-6, 0.0
                for code, val in _options(body, 8, end):
                    if code == 9 and val:            # if_tsresol
                        r = val[0]
                        unit = 2.0 ** -(r & 0x7F) if r & 0x80 else 10.0 ** -r
                    elif code == 14 and len(val) >= 8:   # if_tsoffset (seconds)
                        offset = float(struct.unpack(end + 'q', val[:8])[0])
                ifaces.append((linktype, unit, offset))
            elif btype == 6:                         # enhanced packet
                iface, hi, lo, cap, orig = struct.unpack_from(end + 'IIIII', body, 0)
                lt, unit, offset = ifaces[iface] if iface < len(ifaces) else (1, 1e-6, 0.0)
                yield ((hi << 32) | lo) * unit + offset, body[20:20 + cap], lt, orig
            elif btype == 2:                         # obsolete packet block
                iface, _drops, hi, lo, cap, orig = struct.unpack_from(end + 'HHIIII', body, 0)
                lt, unit, offset = ifaces[iface] if iface < len(ifaces) else (1, 1e-6, 0.0)
                yield ((hi << 32) | lo) * unit + offset, body[20:20 + cap], lt, orig
            elif btype == 3:                         # simple packet (no timestamp)
                orig = struct.unpack_from(end + 'I', body, 0)[0]
                lt = ifaces[0][0] if ifaces else 1
                yield 0.0, body[4:4 + orig], lt, orig


def capture_summary(path: str | Path) -> dict:
    """Packet count, time span and link types by scanning the file once."""
    n, first, last, lts = 0, None, None, set()
    for ts, _data, lt, _orig in read_packets(path):
        n += 1
        first = ts if first is None else min(first, ts)
        last = ts if last is None else max(last, ts)
        lts.add(lt)
    first, last = first or 0.0, last or 0.0
    return {'n_packets': n, 'start_ts': first, 'end_ts': last, 'duration_s': last - first,
            'link_type': ','.join(str(x) for x in sorted(lts))}
