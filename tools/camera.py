"""Stand-in for a site camera: plays a film as an RTSP stream on this computer.

    python -m tools.camera --film 16          # rtsp://127.0.0.1:8554/site until Ctrl+C

Needs ffmpeg and MediaMTX (an RTSP server, MIT licence). MediaMTX is looked for in the environment variable
MEDIAMTX, in var/bin/ and on the PATH. On Windows: winget install bluenviron.mediamtx
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from sitecam.paths import DATA, RAW, VAR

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
    """H.264 copy of the film at up to 8 Mbit/s with one key frame per second, as a site camera would send it.
    Made once; takes a few minutes."""
    file = {v["film"]: v["file"] for v in json.loads((DATA / "sources.json").read_text(encoding="utf-8"))["videos"]}[film]
    out = VAR / "stream" / f"{Path(file).stem}.mp4"
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(RAW / "video" / file), "-an",
                    "-threads", "2", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-maxrate", "8M", "-bufsize", "8M",
                    "-pix_fmt", "yuv420p", "-g", "30", "-bf", "0", str(tmp)], check=True)
    tmp.replace(out)
    return out


class Camera:
    """The server and the sender as two processes that can be broken separately."""

    def __init__(self, film: str):
        self.film = stream_copy(film)
        self.server = self.sender = None

    def start_server(self) -> None:
        cfg = VAR / "mediamtx.yml"
        cfg.write_text(CONFIG, encoding="utf-8")
        self.server = subprocess.Popen([server_program(), str(cfg)], cwd=VAR,      # it writes a key pair into the folder it starts in
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def start_sender(self) -> None:
        self.sender = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-re", "-stream_loop", "-1", "-i", str(self.film), "-c", "copy",
             "-f", "rtsp", "-rtsp_transport", "tcp", URL], stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def start(self) -> None:
        self.start_server()
        time.sleep(1)
        self.start_sender()

    def tend(self) -> bool:
        """Start the sender again if it ended by itself, as a real camera would. True if that was needed."""
        if self.sender and self.sender.poll() is not None:
            self.start_sender()
            return True
        return False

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
            cam.tend()
    except KeyboardInterrupt:
        pass
    finally:
        cam.stop()


if __name__ == "__main__":
    main()
