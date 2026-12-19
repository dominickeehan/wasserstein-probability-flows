# Lists or extracts members of a remote zip archive with HTTP range requests, without downloading the whole file.
import io, sys, urllib.request, zipfile
class Remote(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos = url, 0
        r = urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60); self.size = int(r.headers["Content-Length"])
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset; return self.pos
    def read(self, n=-1):
        if n < 0: n = self.size - self.pos
        if n == 0 or self.pos >= self.size: return b""
        end = min(self.pos + n, self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        data = urllib.request.urlopen(req, timeout=300).read(); self.pos += len(data); return data
    def readinto(self, b): d = self.read(len(b)); b[:len(d)] = d; return len(d)
if __name__ == "__main__":
    url = sys.argv[1]; z = zipfile.ZipFile(io.BufferedReader(Remote(url), buffer_size=1 << 20))
    if len(sys.argv) == 2:
        for i in z.infolist(): print(i.filename, i.compress_size, i.file_size)
    else:
        for name in sys.argv[3:]:
            with z.open(name) as src, open(sys.argv[2] + "/" + name.replace("/", "__"), "wb") as dst:
                while True:
                    chunk = src.read(1 << 22)
                    if not chunk: break
                    dst.write(chunk)
