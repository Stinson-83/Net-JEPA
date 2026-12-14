"""List a remote zip (HTTP range requests) and extract one member (optionally only its first
MAX_MB megabytes), without downloading the archive.
Usage: python -I scripts/stage0/remote_zip.py URL [member OUT_PATH [MAX_MB]]"""
import io, sys, urllib.request, zipfile


class HttpFile(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method='HEAD')) as r:
            self.size = int(r.headers['Content-Length'])
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]; return self.pos
    def read(self, n=-1):
        if n < 0: n = self.size - self.pos
        if n == 0 or self.pos >= self.size: return b''
        end = min(self.pos + n, self.size) - 1
        req = urllib.request.Request(self.url, headers={'Range': f'bytes={self.pos}-{end}'})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=60) as r: data = r.read()
                break
            except Exception:
                if attempt == 4: raise
        self.pos += len(data); return data
    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d; return len(d)


if __name__ == '__main__':
    z = zipfile.ZipFile(io.BufferedReader(HttpFile(sys.argv[1]), buffer_size=1 << 20))
    if len(sys.argv) == 2:
        for i in sorted(z.infolist(), key=lambda i: i.file_size):
            print(i.file_size, i.filename)
    else:
        limit = int(float(sys.argv[4]) * (1 << 20)) if len(sys.argv) > 4 else None
        with z.open(sys.argv[2]) as src, open(sys.argv[3], 'wb') as dst:
            n = 0
            while limit is None or n < limit:
                b = src.read(1 << 20)
                if not b: break
                dst.write(b); n += len(b)
