"""Stand-in for a site camera: plays a film as an RTSP stream on this computer.

    python -m tools.camera --film 16          # rtsp://127.0.0.1:8554/site until Ctrl+C

Needs ffmpeg and MediaMTX (an RTSP server, MIT licence). MediaMTX is looked for in the environment variable
MEDIAMTX, in var/bin/ and on the PATH. On Windows: winget install bluenviron.mediamtx
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import time
from pathlib import Path

from sitecam.paths import RAW, VAR

PORT = 8554
URL = f"rtsp://127.0.0.1:{PORT}/site"
CONFIG = f"""logLevel: warn
rtspAddress: 127.0.0.1:{PORT}
rtspTransports: [tcp]
rtmp: no
hls: no
webrtc: no
srt: no
api: no
paths:
  all_others:
"""


def server_program() -> str:
    for c in (os.environ.get("MEDIAMTX"), str(VAR / "bin" / "mediamtx.exe"), str(VAR / "bin" / "mediamtx"),
              shutil.which("mediamtx")):
        if c and Path(c).is_file():
            return c
    raise SystemExit("MediaMTX not found; see the top of tools/camera.py")


def stream_copy(film: str) -> Path:
    """H.264 copy of the film (what cameras send), one key frame per second. Made once."""
    out = VAR / "stream" / f"moira_{film}.mp4"
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part.mp4")
    for codec in (["h264_nvenc", "-preset", "p4", "-b:v", "8M"], ["libx264", "-preset", "veryfast", "-crf", "20"]):
        r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(RAW / "video" / f"moira_{film}.webm"), "-an",
                            "-c:v", *codec, "-pix_fmt", "yuv420p", "-g", "30", "-bf", "0", str(tmp)])
        if r.returncode == 0:
            tmp.replace(out)
            return out
    raise SystemExit("could not make the H.264 copy")


class Camera:
    """The server and the sender as two processes that can be broken separately."""

    def __init__(self, film: str):
        self.film = stream_copy(film)
        self.server = self.sender = None

    def start_server(self) -> None:
        cfg = VAR / "mediamtx.yml"
        cfg.write_text(CONFIG, encoding="utf-8")
        self.server = subprocess.Popen([server_program(), str(cfg)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def start_sender(self) -> None:
        self.sender = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-re", "-stream_loop", "-1", "-i", str(self.film), "-c", "copy",
             "-f", "rtsp", "-rtsp_transport", "tcp", URL], stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def start(self) -> None:
        self.start_server()
        time.sleep(1)
        self.start_sender()

    @staticmethod
    def kill(p) -> None:
        if p and p.poll() is None:
            p.kill()
            p.wait(5)

    def stop(self) -> None:
        self.kill(self.sender)
        self.kill(self.server)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--film", default="16")
    a = ap.parse_args()
    cam = Camera(a.film)
    cam.start()
    print(f"playing film {a.film} at {URL} (Ctrl+C to stop)", flush=True)
    try:
        while True:
            time.sleep(1)
            if cam.server.poll() is not None:
                raise SystemExit("the RTSP server ended; is port 8554 in use?")
            if cam.sender.poll() is not None:
                cam.start_sender()
    except KeyboardInterrupt:
        pass
    finally:
        cam.stop()


if __name__ == "__main__":
    main()
