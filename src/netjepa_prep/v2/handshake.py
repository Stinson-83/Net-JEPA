"""Unencrypted handshake facts used ONLY for labelling (Step 5), never as features:
TLS ClientHello SNI, QUIC Initial SNI and DNS answers."""
from __future__ import annotations

import hashlib
import hmac
import socket
import struct

# ── TLS ClientHello ────────────────────────────────────────────────────────


def sni_from_client_hello(hs: bytes) -> str | None:
    """SNI from a ClientHello handshake message (starting at the type byte)."""
    try:
        if hs[0] != 0x01:
            return None
        end = 4 + int.from_bytes(hs[1:4], 'big')
        p = 4 + 2 + 32                                   # version, random
        p += 1 + hs[p]                                   # session id
        p += 2 + struct.unpack_from('!H', hs, p)[0]      # cipher suites
        p += 1 + hs[p]                                   # compression methods
        ext_end = min(p + 2 + struct.unpack_from('!H', hs, p)[0], end, len(hs))
        p += 2
        while p + 4 <= ext_end:
            etype, elen = struct.unpack_from('!HH', hs, p)
            p += 4
            if etype == 0 and elen >= 5:
                nlen = struct.unpack_from('!H', hs, p + 3)[0]
                return hs[p + 5: p + 5 + nlen].decode('ascii', 'replace').lower()
            p += elen
    except (IndexError, struct.error):
        pass
    return None




class TlsSniExtractor:
    """Finds the SNI even when the ClientHello spans several TCP segments (post-quantum key
    shares make that common) or several TLS records. Segments are buffered by sequence
    number, so duplicated (VLC doubling), retransmitted and out-of-order segments are fine."""

    def __init__(self, max_bytes: int = 16384, max_pending: int = 4096, max_segments: int = 64):
        self.max_bytes = max_bytes
        self.max_pending = max_pending
        self.max_segments = max_segments
        self._pending: dict[tuple, list] = {}            # key -> [base_seq, {rel_offset: bytes}]

    @staticmethod
    def _stream(segs: dict) -> bytes:
        out = bytearray()
        for off in sorted(segs):
            if off > len(out):
                break
            out += segs[off][len(out) - off:]
        return bytes(out)

    def feed(self, key: tuple, seq: int, payload: bytes, is_ch: bool) -> str | None:
        pend = self._pending.get(key)
        if pend is None:
            if not is_ch:
                return None
            if len(self._pending) >= self.max_pending:
                self._pending.pop(next(iter(self._pending)))
            pend = self._pending[key] = [seq, {}]
        off = (seq - pend[0]) & 0xFFFFFFFF
        if off >= self.max_bytes:                       # before the ClientHello, or far past it
            return None
        if len(payload) > len(pend[1].get(off, b'')):
            pend[1][off] = payload
        hs, need_more = client_hello_from_records(self._stream(pend[1]))
        if need_more and len(pend[1]) < self.max_segments:
            return None
        self._pending.pop(key, None)
        return sni_from_client_hello(hs) if hs else None


def client_hello_from_records(data: bytes) -> tuple[bytes | None, bool]:
    """``(handshake_bytes, need_more)`` for a byte stream of TLS records carrying a ClientHello,
    which may be fragmented over several handshake records."""
    hs, p = bytearray(), 0
    while p + 5 <= len(data):
        if data[p] != 0x16:
            return None, False
        rec_len = struct.unpack_from('!H', data, p + 3)[0]
        hs += data[p + 5: p + 5 + rec_len]
        if len(hs) >= 4:
            if hs[0] != 0x01:
                return None, False
            need = 4 + int.from_bytes(hs[1:4], 'big')
            if len(hs) >= need:
                return bytes(hs[:need]), False
        if p + 5 + rec_len > len(data):
            return None, True
        p += 5 + rec_len
    return None, len(data) < 16384


# ── QUIC Initial ───────────────────────────────────────────────────────────
# RFC 9001 §5.2 (v1) and RFC 9369 (v2): Initial packets are protected with keys
# derived from the client's Destination Connection ID, so any observer can read
# the ClientHello they carry.

_QUIC_VERSIONS = {
    0x00000001: (bytes.fromhex('38762cf7f55934b34d179ae6a4c80cadccbb7f0a'), b'quic ', 0),
    0x6B3343CF: (bytes.fromhex('0dede3def700a6db819381be6e269dcbf9bd2ed9'), b'quicv2 ', 1),
}


def _hkdf_extract(salt: bytes, ikm: bytes) -> bytes:
    return hmac.new(salt, ikm, hashlib.sha256).digest()


def hkdf_expand_label(secret: bytes, label: bytes, length: int) -> bytes:
    full = b'tls13 ' + label
    info = struct.pack('!H', length) + bytes([len(full)]) + full + b'\x00'
    out, block, i = b'', b'', 1
    while len(out) < length:
        block = hmac.new(secret, block + info + bytes([i]), hashlib.sha256).digest()
        out += block
        i += 1
    return out[:length]


def quic_client_initial_keys(dcid: bytes, version: int = 1) -> tuple[bytes, bytes, bytes]:
    """(key, iv, header-protection key) for client Initial packets."""
    salt, prefix, _ = _QUIC_VERSIONS[version]
    initial = _hkdf_extract(salt, dcid)
    client = hkdf_expand_label(initial, b'client in', 32)
    return (hkdf_expand_label(client, prefix + b'key', 16),
            hkdf_expand_label(client, prefix + b'iv', 12),
            hkdf_expand_label(client, prefix + b'hp', 16))


def _varint(buf: bytes, p: int) -> tuple[int, int]:
    first = buf[p]
    ln = 1 << (first >> 6)
    val = first & 0x3F
    for i in range(1, ln):
        val = (val << 8) | buf[p + i]
    return val, p + ln


def quic_initial_crypto_frames(datagram: bytes) -> list[tuple[int, bytes]] | None:
    """Decrypt the first QUIC packet of a UDP datagram if it is a client Initial
    and return its CRYPTO frames as ``(offset, data)``. ``None`` if it is not
    one, cannot be authenticated, or `cryptography` is not installed."""
    try:
        from cryptography.exceptions import InvalidTag
        from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    except ImportError:
        return None
    try:
        b0 = datagram[0]
        if (b0 & 0xC0) != 0xC0:
            return None
        version = struct.unpack_from('!I', datagram, 1)[0]
        if version not in _QUIC_VERSIONS:
            return None
        if ((b0 & 0x30) >> 4) != _QUIC_VERSIONS[version][2]:
            return None                                  # not an Initial packet
        p = 5
        dcid = datagram[p + 1: p + 1 + datagram[p]]
        p += 1 + datagram[p]
        p += 1 + datagram[p]                             # source connection id
        token_len, p = _varint(datagram, p)
        p += token_len
        length, p = _varint(datagram, p)
        pn_off = p
        key, iv, hp = quic_client_initial_keys(dcid, version)
        sample = datagram[pn_off + 4: pn_off + 20]
        if len(sample) < 16:
            return None
        mask = Cipher(algorithms.AES(hp), modes.ECB()).encryptor().update(sample)
        b0 ^= mask[0] & 0x0F
        pn_len = (b0 & 0x03) + 1
        pn_bytes = bytes(datagram[pn_off + i] ^ mask[1 + i] for i in range(pn_len))
        header = bytes([b0]) + datagram[1:pn_off] + pn_bytes
        nonce = bytes(a ^ b for a, b in zip(iv, b'\x00' * (12 - pn_len) + pn_bytes))
        ciphertext = datagram[pn_off + pn_len: pn_off + length]
        try:
            plain = AESGCM(key).decrypt(nonce, ciphertext, header)
        except InvalidTag:
            return None                                  # server Initial, or truncated capture
        return _crypto_frames(plain)
    except (IndexError, struct.error, ValueError):
        return None


def _crypto_frames(plain: bytes) -> list[tuple[int, bytes]]:
    frames, p = [], 0
    try:
        while p < len(plain):
            ftype = plain[p]
            p += 1
            if ftype in (0x00, 0x01):                    # PADDING, PING
                continue
            if ftype in (0x02, 0x03):                    # ACK
                _, p = _varint(plain, p)
                _, p = _varint(plain, p)
                count, p = _varint(plain, p)
                _, p = _varint(plain, p)
                for _ in range(count * 2):
                    _, p = _varint(plain, p)
                if ftype == 0x03:
                    for _ in range(3):
                        _, p = _varint(plain, p)
                continue
            if ftype == 0x06:                            # CRYPTO
                off, p = _varint(plain, p)
                ln, p = _varint(plain, p)
                frames.append((off, plain[p:p + ln]))
                p += ln
                continue
            break                                        # any other frame: stop
    except IndexError:
        pass
    return frames


class QuicSniExtractor:
    """Reassembles the CRYPTO stream of a connection's client Initial packets
    (the ClientHello is often split over two packets and sent out of order)."""

    def __init__(self, max_packets: int = 6, max_conns: int = 4096):
        self.max_packets = max_packets
        self.max_conns = max_conns
        self._conns: dict[tuple, list] = {}              # key -> [n_packets, {offset: data}]
        self._done: set[tuple] = set()

    def feed(self, key: tuple, datagram: bytes) -> str | None:
        if key in self._done:
            return None
        frames = quic_initial_crypto_frames(datagram)
        if not frames:
            return None
        if key not in self._conns and len(self._conns) >= self.max_conns:
            self._conns.pop(next(iter(self._conns)))
        st = self._conns.setdefault(key, [0, {}])
        new = False
        for off, data in frames:
            if len(data) > len(st[1].get(off, b'')):
                st[1][off], new = data, True
        if not new:
            return None                                  # duplicate Initial (VLC doubling, retransmit)
        st[0] += 1
        stream, nxt = bytearray(), 0
        for off in sorted(st[1]):
            if off > nxt:
                break
            stream += st[1][off][nxt - off:]
            nxt = len(stream)
        sni = None
        complete = len(stream) >= 4 and len(stream) >= 4 + int.from_bytes(stream[1:4], 'big')
        if complete:
            sni = sni_from_client_hello(bytes(stream))
        if complete or st[0] >= self.max_packets:
            self._conns.pop(key, None)
            if len(self._done) > 100_000:
                self._done.clear()
            self._done.add(key)
        return sni


# ── DNS ────────────────────────────────────────────────────────────────────


def _dns_name(buf: bytes, p: int) -> tuple[str, int]:
    labels, end, jumps = [], None, 0
    while True:
        ln = buf[p]
        if ln == 0:
            p += 1
            break
        if ln & 0xC0 == 0xC0:                            # compression pointer
            if end is None:
                end = p + 2
            p = ((ln & 0x3F) << 8) | buf[p + 1]
            jumps += 1
            if jumps > 32:
                raise ValueError('dns pointer loop')
            continue
        labels.append(buf[p + 1: p + 1 + ln].decode('ascii', 'replace'))
        p += 1 + ln
    return '.'.join(labels).lower(), (end if end is not None else p)


def parse_dns_response(payload: bytes) -> list[dict]:
    """Answer records of a DNS response: one dict per A / AAAA / CNAME record,
    all attributed to the *queried* name (so CNAME chains are already followed)."""
    try:
        _id, flags, qd, an, _ns, _ar = struct.unpack_from('!HHHHHH', payload, 0)
        if not flags & 0x8000 or qd < 1 or an < 1:
            return []
        p, qname = 12, ''
        for i in range(qd):
            name, p = _dns_name(payload, p)
            if i == 0:
                qname = name
            p += 4
        out = []
        for _ in range(an):
            _rname, p = _dns_name(payload, p)
            rtype, _cls, ttl, rdlen = struct.unpack_from('!HHIH', payload, p)
            p += 10
            if rtype == 1 and rdlen == 4:
                out.append({'name': qname, 'answer_ip': socket.inet_ntop(socket.AF_INET, payload[p:p + 4]),
                            'cname': '', 'ttl': ttl})
            elif rtype == 28 and rdlen == 16:
                out.append({'name': qname, 'answer_ip': socket.inet_ntop(socket.AF_INET6, payload[p:p + 16]),
                            'cname': '', 'ttl': ttl})
            elif rtype == 5:
                cname, _ = _dns_name(payload, p)
                out.append({'name': qname, 'answer_ip': '', 'cname': cname, 'ttl': ttl})
            p += rdlen
        return out
    except (IndexError, struct.error, ValueError):
        return []
