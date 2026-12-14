"""Packet decoding for Step 2: link layer -> (tunnels) -> inner IP -> TCP/UDP.

Hand-written on raw bytes so that tunnels are peeled explicitly and the result
never depends on a dissector's defaults. All sizes come from the IP/UDP/TCP
length fields, not from the captured length, so a short snaplen does not change
them."""
from __future__ import annotations

import socket
import struct
import zlib
from collections import Counter

# pcap link types
DLT_NULL, DLT_EN10MB, DLT_LOOP, DLT_LINUX_SLL, DLT_LINUX_SLL2 = 0, 1, 108, 113, 276
DLT_RAW = (12, 14, 101, 228, 229)

ETH_IP4, ETH_IP6, ETH_PPPOE, ETH_MPLS = 0x0800, 0x86DD, 0x8864, 0x8847
ETH_VLAN = (0x8100, 0x88A8, 0x9100)

TCP_FIN, TCP_SYN, TCP_RST, TCP_PSH, TCP_ACK = 0x01, 0x02, 0x04, 0x08, 0x10

# Column order of one decoded packet (see Decoder.decode).
PACKET_COLUMNS = [
    'ts', 'src_ip', 'dst_ip', 'src_port', 'dst_port', 'proto', 'ip_version',
    'ip_len', 'l4_header_len', 'payload_len', 'tcp_flags', 'seq', 'ack', 'window',
    'tcp_ts_val', 'tcp_ts_ecr', 'mss_option', 'ttl', 'ip_id', 'tunnel_type', 'teid',
    'vlan_id', 'is_fragment', 'is_tls_ch', 'is_quic_long', 'pkt_hash',
]

_MAX_DEPTH = 4


class _Ctx:
    __slots__ = ('tunnels', 'teid', 'vlan', 'depth')

    def __init__(self) -> None:
        self.tunnels: list[str] = []
        self.teid = -1
        self.vlan = -1
        self.depth = 0


def is_quic_long_header(payload: bytes) -> bool:
    """QUIC long header: header-form and fixed bits set, a version field, and a
    plausible DCID length. (RTP also sets the top bit but clears the fixed bit.)"""
    return (len(payload) >= 7 and (payload[0] & 0xC0) == 0xC0
            and payload[1:5] != b'\x00\x00\x00\x00' and payload[5] <= 20)


def is_tls_client_hello(payload: bytes) -> bool:
    return len(payload) >= 6 and payload[0] == 0x16 and payload[1] == 0x03 and payload[5] == 0x01


class Decoder:
    def __init__(self, decap=('vlan', 'gtpu', 'gre', 'vxlan', 'ipip'),
                 gtpu_port: int = 2152, vxlan_port: int = 4789):
        self.decap = set(decap)
        self.gtpu_port = gtpu_port
        self.vxlan_port = vxlan_port
        self.stats: Counter = Counter()
        self._ipcache: dict[bytes, str] = {}

    def _ip_str(self, raw: bytes) -> str:
        s = self._ipcache.get(raw)
        if s is None:
            s = socket.inet_ntop(socket.AF_INET if len(raw) == 4 else socket.AF_INET6, raw)
            if len(self._ipcache) < 1_000_000:
                self._ipcache[raw] = s
        return s

    def decode(self, ts: float, buf: bytes, linktype: int):
        """Return ``(row, l4_payload)`` or ``None`` when the frame carries no IP
        packet. ``row`` follows PACKET_COLUMNS; ``l4_payload`` is the captured
        TCP/UDP payload (possibly truncated), used only for SNI/DNS extraction."""
        ctx = _Ctx()
        try:
            res = self._link(buf, linktype, ctx)
        except (IndexError, struct.error):
            self.stats['truncated'] += 1
            return None
        if res is None:
            return None
        row, payload = res
        row[0] = ts
        return row, payload

    # ── link layer ────────────────────────────────────────────────────────
    def _link(self, buf, lt, ctx):
        if lt == DLT_EN10MB:
            return self._ethertype(struct.unpack_from('!H', buf, 12)[0], buf, 14, ctx)
        if lt in DLT_RAW:
            return self._ip(buf, 0, ctx)
        if lt == DLT_LINUX_SLL:
            return self._ethertype(struct.unpack_from('!H', buf, 14)[0], buf, 16, ctx)
        if lt == DLT_LINUX_SLL2:
            return self._ethertype(struct.unpack_from('!H', buf, 0)[0], buf, 20, ctx)
        if lt in (DLT_NULL, DLT_LOOP):
            return self._ip(buf, 4, ctx)
        self.stats[f'unsupported_linktype_{lt}'] += 1
        return None

    def _ethertype(self, et, buf, off, ctx):
        while et in ETH_VLAN:
            if 'vlan' not in self.decap:
                self.stats['vlan_not_decapsulated'] += 1
                return None
            ctx.vlan = struct.unpack_from('!H', buf, off)[0] & 0x0FFF
            et = struct.unpack_from('!H', buf, off + 2)[0]
            off += 4
        if et == ETH_PPPOE:
            ppp = struct.unpack_from('!H', buf, off + 6)[0]
            off += 8
            et = ETH_IP4 if ppp == 0x0021 else ETH_IP6 if ppp == 0x0057 else 0
        if et == ETH_MPLS:
            while True:
                label = struct.unpack_from('!I', buf, off)[0]
                off += 4
                if label & 0x100:
                    break
            return self._ip(buf, off, ctx)
        if et in (ETH_IP4, ETH_IP6):
            return self._ip(buf, off, ctx)
        self.stats['non_ip'] += 1
        return None

    # ── network layer ─────────────────────────────────────────────────────
    def _ip(self, buf, off, ctx):
        ctx.depth += 1
        version = buf[off] >> 4
        frag_off, more_frags = 0, False
        if version == 4:
            ihl = (buf[off] & 0x0F) * 4
            total, ip_id, fo = struct.unpack_from('!HHH', buf, off + 2)
            ttl, proto = buf[off + 8], buf[off + 9]
            src, dst = buf[off + 12:off + 16], buf[off + 16:off + 20]
            more_frags, frag_off = bool(fo & 0x2000), fo & 0x1FFF
            ip_len = total if total else len(buf) - off      # 0 = segmentation offload
            l4 = off + ihl
        elif version == 6:
            plen = struct.unpack_from('!H', buf, off + 4)[0]
            proto, ttl, ip_id = buf[off + 6], buf[off + 7], 0
            src, dst = buf[off + 8:off + 24], buf[off + 24:off + 40]
            ip_len = 40 + plen if plen else len(buf) - off
            l4 = off + 40
            while proto in (0, 43, 44, 51, 60):               # extension headers
                nxt = buf[l4]
                if proto == 44:
                    fo = struct.unpack_from('!H', buf, l4 + 2)[0]
                    frag_off, more_frags = fo >> 3, bool(fo & 1)
                    l4 += 8
                elif proto == 51:
                    l4 += (buf[l4 + 1] + 2) * 4
                else:
                    l4 += (buf[l4 + 1] + 1) * 8
                proto = nxt
        else:
            self.stats['non_ip'] += 1
            return None

        l4_len = max(ip_len - (l4 - off), 0)
        is_fragment = more_frags or frag_off > 0
        later_fragment = frag_off > 0

        if not later_fragment and ctx.depth < _MAX_DEPTH:
            inner = self._tunnel(buf, l4, proto, ctx)
            if inner is not None:
                return inner if inner != 'drop' else None

        sport = dport = hdr = flags = seq = ack = win = mss = 0
        tsval = tsecr = -1
        payload = b''
        tls_ch = quic = False
        plen_l4 = l4_len
        if later_fragment:
            pass                                             # no L4 header in this fragment
        elif proto == 6:
            sport, dport, seq, ack, of, win = struct.unpack_from('!HHIIHH', buf, l4)
            hdr = (of >> 12) * 4
            flags = of & 0xFF
            mss, tsval, tsecr = _tcp_options(buf, l4 + 20, l4 + hdr)
            plen_l4 = max(l4_len - hdr, 0)
            payload = buf[l4 + hdr: off + ip_len]
            tls_ch = is_tls_client_hello(payload)
        elif proto == 17:
            sport, dport, ulen = struct.unpack_from('!HHH', buf, l4)
            hdr = 8
            plen_l4 = max((ulen if ulen else l4_len) - 8, 0)
            payload = buf[l4 + 8: off + ip_len]
            quic = is_quic_long_header(payload)

        row = [0.0, self._ip_str(src), self._ip_str(dst), sport, dport, proto, version,
               ip_len, hdr, plen_l4, flags, seq, ack, win, tsval, tsecr, mss, ttl, ip_id,
               '+'.join(ctx.tunnels), ctx.teid, ctx.vlan, is_fragment, tls_ch, quic,
               zlib.crc32(buf[off: off + ip_len])]
        return row, payload

    # ── tunnels ───────────────────────────────────────────────────────────
    def _tunnel(self, buf, l4, proto, ctx):
        """Return the decoded inner packet, ``None`` if this is not a tunnel."""
        if proto == 17 and len(buf) >= l4 + 16:
            sport, dport = struct.unpack_from('!HH', buf, l4)
            if 'gtpu' in self.decap and self.gtpu_port in (sport, dport):
                g = buf[l4 + 8]
                # version 1, protocol type GTP, message type G-PDU
                if (g >> 5) == 1 and (g & 0x10) and buf[l4 + 9] == 0xFF:
                    p = l4 + 16
                    if g & 0x07:                             # optional seq / N-PDU / next-ext fields
                        nxt = buf[p + 3]
                        p += 4
                        while (g & 0x04) and nxt:            # extension header chain
                            ln = buf[p] * 4
                            if ln == 0:
                                break
                            nxt = buf[p + ln - 1]
                            p += ln
                    if (buf[p] >> 4) in (4, 6):
                        ctx.tunnels.append('gtpu')
                        ctx.teid = struct.unpack_from('!I', buf, l4 + 12)[0]
                        return self._ip(buf, p, ctx) or 'drop'
            if 'vxlan' in self.decap and dport == self.vxlan_port and buf[l4 + 8] & 0x08:
                ctx.tunnels.append('vxlan')
                p = l4 + 16
                return self._ethertype(struct.unpack_from('!H', buf, p + 12)[0], buf, p + 14, ctx) or 'drop'
        elif proto == 47 and 'gre' in self.decap:
            gflags, ptype = struct.unpack_from('!HH', buf, l4)
            p = l4 + 4 + (4 if gflags & 0x8000 else 0) + (4 if gflags & 0x2000 else 0) \
                + (4 if gflags & 0x1000 else 0)
            if ptype in (ETH_IP4, ETH_IP6):
                ctx.tunnels.append('gre')
                return self._ip(buf, p, ctx) or 'drop'
            if ptype == 0x6558:                              # transparent Ethernet bridging
                ctx.tunnels.append('gre')
                return self._ethertype(struct.unpack_from('!H', buf, p + 12)[0], buf, p + 14, ctx) or 'drop'
        elif proto in (4, 41) and 'ipip' in self.decap:
            ctx.tunnels.append('ipip')
            return self._ip(buf, l4, ctx) or 'drop'
        return None


def _tcp_options(buf: bytes, start: int, end: int) -> tuple[int, int, int]:
    mss, tsval, tsecr = 0, -1, -1
    i = start
    end = min(end, len(buf))
    while i < end:
        kind = buf[i]
        if kind == 0:
            break
        if kind == 1:
            i += 1
            continue
        if i + 1 >= end:
            break
        ln = buf[i + 1]
        if ln < 2:
            break
        if kind == 2 and ln == 4 and i + 4 <= end:
            mss = struct.unpack_from('!H', buf, i + 2)[0]
        elif kind == 8 and ln == 10 and i + 10 <= end:
            tsval, tsecr = struct.unpack_from('!II', buf, i + 2)
        i += ln
    return mss, tsval, tsecr
