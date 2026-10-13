"""Small Scapy-built captures that exercise each edge case of preprocessing v2.

Every builder returns a list of Scapy packets with ``.time`` set. ``write``
stores them as pcap (or pcapng). Run this file to dump all cases to a folder:

    python tests/preprocessing_v2/make_synthetic_pcaps.py /tmp/v2_synthetic
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path

from scapy.all import DNS, DNSQR, DNSRR, IP, TCP, UDP, Dot1Q, Ether, Raw, wrpcap

CLIENT, SERVER = '192.168.1.10', '93.184.216.34'
MAC_C, MAC_S = '02:00:00:00:00:01', '02:00:00:00:00:02'


def client_hello(sni: str, pad: int = 0) -> bytes:
    """A minimal TLS 1.2-style ClientHello handshake message with an SNI.
    ``pad`` adds a padding extension BEFORE the SNI (to push it into a later
    TCP segment / QUIC packet)."""
    name = sni.encode()
    ext = b''
    if pad:
        ext += struct.pack('!HH', 21, pad) + b'\x00' * pad
    sni_ext = struct.pack('!H', len(name) + 3) + b'\x00' + struct.pack('!H', len(name)) + name
    ext += struct.pack('!HH', 0, len(sni_ext)) + sni_ext
    body = (b'\x03\x03' + b'\x11' * 32 + b'\x00' + struct.pack('!H', 2) + b'\x13\x01'
            + b'\x01\x00' + struct.pack('!H', len(ext)) + ext)
    return b'\x01' + len(body).to_bytes(3, 'big') + body


def tls_record(handshake: bytes) -> bytes:
    return b'\x16\x03\x01' + struct.pack('!H', len(handshake)) + handshake


def quic_client_initial(sni: str, dcid: bytes = bytes.fromhex('8394c8f03e515708'),
                        pad: int = 0, offset: int = 0, crypto: bytes | None = None) -> bytes:
    """An RFC 9001 client Initial packet (QUIC v1) carrying a ClientHello."""
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from netjepa.preprocessing_v2.handshake import quic_client_initial_keys

    def varint(v: int) -> bytes:
        return struct.pack('!H', 0x4000 | v) if v >= 64 else bytes([v])

    data = client_hello(sni, pad) if crypto is None else crypto
    frames = b'\x06' + varint(offset) + varint(len(data)) + data
    frames += b'\x00' * max(0, 1162 - len(frames))               # PADDING
    pn = b'\x00\x00\x00\x02'
    header = (bytes([0xC3]) + b'\x00\x00\x00\x01' + bytes([len(dcid)]) + dcid + b'\x00'
              + b'\x00' + varint(len(pn) + len(frames) + 16) + pn)
    key, iv, hp = quic_client_initial_keys(dcid, 1)
    nonce = bytes(a ^ b for a, b in zip(iv, b'\x00' * 8 + pn))
    ct = AESGCM(key).encrypt(nonce, frames, header)
    mask = Cipher(algorithms.AES(hp), modes.ECB()).encryptor().update(ct[:16])
    first = header[0] ^ (mask[0] & 0x0F)
    pn_off = len(header) - 4
    masked_pn = bytes(header[pn_off + i] ^ mask[1 + i] for i in range(4))
    return bytes([first]) + header[1:pn_off] + masked_pn + ct


def _eth(src_ip: str) -> Ether:
    return Ether(src=MAC_C, dst=MAC_S) if src_ip == CLIENT else Ether(src=MAC_S, dst=MAC_C)


class Tcp:
    """Tiny TCP conversation builder that tracks sequence numbers."""

    def __init__(self, c=CLIENT, s=SERVER, sport=40000, dport=443, t0=1000.0,
                 isn_c=1000, isn_s=5000, mss=1460, wrap=None, ttl=64):
        self.c, self.s, self.sport, self.dport = c, s, sport, dport
        self.t, self.seq = t0, {c: isn_c, s: isn_s}
        self.mss, self.wrap, self.ttl = mss, wrap, ttl
        self.pkts: list = []

    def _emit(self, src, flags, payload=b'', seq=None, dt=0.01, options=None):
        dst = self.s if src == self.c else self.c
        sport, dport = (self.sport, self.dport) if src == self.c else (self.dport, self.sport)
        l4 = TCP(sport=sport, dport=dport, flags=flags, seq=self.seq[src] if seq is None else seq,
                 ack=self.seq[dst] if 'A' in flags else 0, window=65535, options=options or [])
        ip = IP(src=src, dst=dst, ttl=self.ttl, id=len(self.pkts) + 1) / l4
        if payload:
            ip = ip / Raw(payload)
        pkt = self.wrap(ip) if self.wrap else Ether(src=MAC_C, dst=MAC_S) / ip
        self.t += dt
        pkt.time = self.t
        self.pkts.append(pkt)
        if seq is None:
            self.seq[src] += len(payload) + (1 if 'S' in flags or 'F' in flags else 0)
        return pkt

    def handshake(self):
        self._emit(self.c, 'S', options=[('MSS', self.mss)])
        self._emit(self.s, 'SA', options=[('MSS', self.mss)])
        self._emit(self.c, 'A')
        return self

    def send(self, who, payload, **kw):
        self._emit(self.c if who == 'c' else self.s, 'PA', payload, **kw)
        return self

    def ack(self, who, **kw):
        self._emit(self.c if who == 'c' else self.s, 'A', **kw)
        return self

    def fin(self):
        self._emit(self.c, 'FA')
        self._emit(self.s, 'A')
        self._emit(self.s, 'FA')
        self._emit(self.c, 'A')
        return self

    def rst(self, who='s'):
        self._emit(self.c if who == 'c' else self.s, 'R')
        return self


def tls_flow(sni='test.example', **kw) -> list:
    """Case 1: handshake, ClientHello with SNI, data both ways, FIN/FIN."""
    t = Tcp(**kw).handshake()
    t.send('c', tls_record(client_hello(sni))).ack('s')
    t.send('s', b'\xaa' * 1000).send('s', b'\xbb' * 1000).ack('c')
    t.send('c', b'\xcc' * 200).ack('s')
    return t.fin().pkts


def tls_flow_split_hello(sni='split.example') -> list:
    """ClientHello spread over two TCP segments, SNI in the second one."""
    t = Tcp().handshake()
    rec = tls_record(client_hello(sni, pad=1500))
    t.send('c', rec[:1400]).send('c', rec[1400:]).ack('s')
    t.send('s', b'\xaa' * 500)
    return t.fin().pkts


def retx_ooo_flow() -> list:
    """Case 2: one out-of-order segment and one retransmission from the server."""
    t = Tcp().handshake()
    t.send('c', tls_record(client_hello('test.example'))).ack('s')
    base = t.seq[SERVER]
    t.send('s', b'\x01' * 1000, seq=base)                 # bytes [0, 1000)
    t.send('s', b'\x03' * 1000, seq=base + 2000)          # bytes [2000, 3000): a hole is left
    t.send('s', b'\x02' * 1000, seq=base + 1000)          # fills the hole  -> out of order
    t.send('s', b'\x01' * 1000, seq=base)                 # already seen    -> retransmission
    t.seq[SERVER] = base + 3000
    return t.ack('c').pkts


def offload_flow() -> list:
    """Case 3: a 20 000-byte segment (TSO/GRO) with MSS 1460."""
    t = Tcp().handshake()
    t.send('c', b'\x10' * 100).ack('s')
    t.send('s', b'\x20' * 20000)
    return t.ack('c').pkts


def udp_flow(c=CLIENT, s=SERVER, sport=50000, dport=443, t0=2000.0, sizes=(100, 200, 300),
             dirs=None, gaps=None, first_payload=None, ttl=64, eth=True) -> list:
    dirs = dirs or [1] * len(sizes)
    gaps = gaps or [0.01] * len(sizes)
    t, pkts = t0, []
    for i, (size, d, gap) in enumerate(zip(sizes, dirs, gaps)):
        t += gap
        payload = (first_payload if i == 0 and first_payload is not None else bytes([0x40 + i % 16]) * size)
        ip = (IP(src=c, dst=s, ttl=ttl, id=i + 1) / UDP(sport=sport, dport=dport) if d == 1
              else IP(src=s, dst=c, ttl=ttl, id=i + 1) / UDP(sport=dport, dport=sport))
        pkt = (Ether(src=MAC_C, dst=MAC_S) / ip / Raw(payload)) if eth else ip / Raw(payload)
        pkt.time = t
        pkts.append(pkt)
    return pkts


def quic_flow(sni='quic.example') -> list:
    """Case 4: QUIC — client Initial (long header, decryptable), then short headers."""
    initial = quic_client_initial(sni)
    pkts = udp_flow(sizes=(len(initial), 1200, 300, 300), dirs=[1, -1, 1, -1], first_payload=initial)
    pkts[1][Raw].load = bytes([0xC1]) + b'\x00\x00\x00\x01' + b'\x00\x08' + b'\x55' * 1193   # server long header
    return pkts


def gtpu_flow(with_seq=False) -> list:
    """Case 5: a TCP flow inside a GTP-U tunnel (outer UDP 2152)."""
    from scapy.contrib.gtp import GTP_U_Header

    def wrap(ip):
        up = ip.src == CLIENT
        outer = IP(src='10.0.0.1' if up else '10.0.0.2', dst='10.0.0.2' if up else '10.0.0.1')
        gtp = GTP_U_Header(teid=0x1234, S=1, seq=7) if with_seq else GTP_U_Header(teid=0x1234)
        return Ether(src=MAC_C, dst=MAC_S) / outer / UDP(sport=2152, dport=2152) / gtp / ip

    t = Tcp(wrap=wrap).handshake()
    t.send('c', b'\x01' * 300).send('s', b'\x02' * 900)
    return t.fin().pkts


def vlan_flow() -> list:
    """Case 6: 802.1Q-tagged traffic."""
    t = Tcp(wrap=lambda ip: Ether(src=MAC_C, dst=MAC_S) / Dot1Q(vlan=7) / ip).handshake()
    t.send('c', b'\x01' * 300).send('s', b'\x02' * 900)
    return t.fin().pkts


def rst_reuse_flow() -> list:
    """Case 7: connection reset, then the same 5-tuple reused by a new SYN."""
    a = Tcp(t0=1000.0, isn_c=1000).handshake().send('c', b'\x01' * 100).send('s', b'\x02' * 100).rst()
    b = Tcp(t0=a.t + 0.5, isn_c=900000, isn_s=800000).handshake().send('c', b'\x03' * 100).send('s', b'\x04' * 100)
    return a.pkts + b.pkts


def idle_split_flow(gap=100.0) -> list:
    """Case 8: one UDP 5-tuple, silent for longer than the idle timeout."""
    return udp_flow(sizes=(100,) * 6, dirs=[1, -1, 1, 1, -1, 1], gaps=[0.01, 0.01, 0.01, gap, 0.01, 0.01])


def private_udp_flow() -> list:
    """Case 9: two private hosts on ephemeral ports — only first_pkt can decide."""
    return udp_flow(c='10.0.0.6', s='10.0.0.5', sport=50002, dport=50001, sizes=(100, 100, 100), dirs=[-1, 1, -1])


def dns_then_flow(name='media.app.example', ip='203.0.113.9') -> list:
    """Case 10: DNS answer, then a UDP media flow to the answered address."""
    q = Ether(src=MAC_C, dst=MAC_S) / IP(src=CLIENT, dst='8.8.8.8') / UDP(sport=5555, dport=53) \
        / DNS(id=1, rd=1, qd=DNSQR(qname=name))
    a = Ether(src=MAC_S, dst=MAC_C) / IP(src='8.8.8.8', dst=CLIENT) / UDP(sport=53, dport=5555) \
        / DNS(id=1, qr=1, rd=1, ra=1, ancount=2, qd=DNSQR(qname=name),
              an=DNSRR(rrname=name, type='CNAME', ttl=60, rdata='edge.cdn.example')
              / DNSRR(rrname='edge.cdn.example', type='A', ttl=60, rdata=ip))
    q.time, a.time = 3000.0, 3000.02
    return [q, a] + udp_flow(s=ip, sport=51000, dport=40000, t0=3000.1, sizes=(500,) * 10,
                             dirs=[1, -1] * 5)


def mdns_packets() -> list:
    """Case 11: mDNS to 224.0.0.251:5353."""
    pkts = []
    for i in range(3):
        p = Ether(src=MAC_C, dst='01:00:5e:00:00:fb') / IP(src=CLIENT, dst='224.0.0.251', id=i + 1) \
            / UDP(sport=5353, dport=5353) / DNS(qd=DNSQR(qname='_services._dns-sd._udp.local', qtype='PTR'))
        p.time = 4000.0 + i
        pkts.append(p)
    return pkts


def duplicate_flow() -> list:
    """Case 12: one data packet captured twice (mirror port)."""
    pkts = tls_flow()
    dup = pkts[5].copy()
    dup.time = float(pkts[5].time) + 0.0002
    return pkts[:6] + [dup] + pkts[6:]


def midstream_port_flow() -> list:
    """No SYN; the first packet seen comes from the server on port 443."""
    return udp_flow(sizes=(800, 100, 800), dirs=[-1, 1, -1])


def long_udp_flow(n=70, step=10.0) -> list:
    """One UDP flow lasting ~700 s (active-timeout continuation)."""
    return udp_flow(sizes=(200,) * n, dirs=[1, -1] * (n // 2), gaps=[step] * n)


def three_packet_flow() -> list:
    """Case 13: sizes 100 up, 1460 down, 0 up; gaps 0, 5 ms, 20 ms."""
    return udp_flow(sizes=(100, 1460, 0), dirs=[1, -1, 1], gaps=[0.0, 0.005, 0.020], t0=5000.0)


CASES = {
    'tls': tls_flow, 'tls_split_hello': tls_flow_split_hello, 'retx_ooo': retx_ooo_flow,
    'offload': offload_flow, 'quic': quic_flow, 'gtpu': gtpu_flow, 'vlan': vlan_flow,
    'rst_reuse': rst_reuse_flow, 'idle_split': idle_split_flow, 'private_udp': private_udp_flow,
    'dns_flow': dns_then_flow, 'mdns': mdns_packets, 'duplicate': duplicate_flow,
    'midstream_port': midstream_port_flow, 'long_udp': long_udp_flow, 'three_packets': three_packet_flow,
}


def write(path: str | Path, pkts: list, linktype: int | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pkts = sorted(pkts, key=lambda p: float(p.time))
    if linktype is None:
        wrpcap(str(path), pkts)
    else:
        wrpcap(str(path), pkts, linktype=linktype)
    return path


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
    out = Path(sys.argv[1] if len(sys.argv) > 1 else 'synthetic_pcaps')
    for name, build in CASES.items():
        print(write(out / f'{name}.pcap', build()))
