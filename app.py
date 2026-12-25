"""
Máy chủ giao diện web cục bộ (0 thư viện web ngoài) cho Hệ thống 3 mô hình AI Sầu Riêng 360°.

Tính năng:
- Nạp cả 3 model YOLO 1 lần duy nhất lúc khởi động.
- Hỗ trợ tải lên Video 360°, 1 Ảnh tĩnh, hoặc Nhiều ảnh đa góc cùng lúc.
- Hỗ trợ HTTP 206 Partial Content (Range Requests) để Safari/Chrome phát mượt video H.264 (.mp4).
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import re
import shutil
import socket
import sys
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlparse

PKG_ROOT = Path(__file__).resolve().parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from pipeline import Durian360Pipeline  # noqa: E402
from video_sampler import IMAGE_EXTS, VIDEO_EXTS, natural_key, validate_options  # noqa: E402

WEB_DIR = PKG_ROOT / "web"
RUNS_DIR = PKG_ROOT / "runs"
ALLOWED_EXTS = IMAGE_EXTS | VIDEO_EXTS
MAX_UPLOAD_BYTES = 500 * 1024 * 1024  # 500 MB
MAX_KEPT_RUNS = 0  # Không xóa mặc định. Chỉ dọn các phiên đã đánh dấu hoàn tất.
JOB_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{4,48}$")
SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def _sanitize_filename(name: str) -> str:
    base = Path(unquote(name or "upload.bin")).name
    cleaned = SAFE_NAME_RE.sub("_", base).strip("._")
    return cleaned or "upload.bin"


def _prune_old_runs(runs_root: Path, keep: int = MAX_KEPT_RUNS) -> None:
    if keep <= 0 or not runs_root.is_dir():
        return
    dirs = sorted(
        (d for d in runs_root.iterdir() if d.is_dir() and not d.is_symlink() and (d / ".completed").is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for old_dir in dirs[keep:]:
        shutil.rmtree(old_dir, ignore_errors=True)


class DurianWebServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: Tuple[str, int],
        pipeline: Durian360Pipeline,
        runs_dir: Path = RUNS_DIR,
    ) -> None:
        self.pipeline = pipeline
        self.runs_dir = Path(runs_dir)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.infer_lock = threading.Lock()
        self.job_lock = threading.Lock()
        self.busy = set()
        super().__init__(server_address, DurianRequestHandler)


class DurianRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        # Giữ log gọn gàng, chỉ in các lỗi hoặc yêu cầu API chính
        msg = format % args
        if "/api/" in msg or " 40" in msg or " 50" in msg:
            sys.stderr.write(f"[WebUI] {self.address_string()} - {msg}\n")

    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_static_file(self, file_path: Path, content_type: str) -> None:
        if not file_path.is_file():
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Không tìm thấy tệp tĩnh."})
            return
        data = file_path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_media_with_range(self, file_path: Path) -> None:
        if not file_path.is_file():
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Không tìm thấy tệp kết quả."})
            return

        total_size = file_path.stat().st_size
        ctype, _ = mimetypes.guess_type(str(file_path))
        if file_path.suffix.lower() == ".mp4":
            ctype = "video/mp4"
        elif file_path.suffix.lower() in (".jpg", ".jpeg"):
            ctype = "image/jpeg"
        elif file_path.suffix.lower() == ".json":
            ctype = "application/json; charset=utf-8"
        ctype = ctype or "application/octet-stream"

        range_header = self.headers.get("Range")
        start = 0
        end = total_size - 1
        status = HTTPStatus.OK

        if range_header and range_header.startswith("bytes="):
            spec = range_header[len("bytes=") :].split(",")[0].strip()
            m = re.match(r"^(\d*)-(\d*)$", spec)
            if m:
                s_str, e_str = m.groups()
                if s_str and e_str:
                    start, end = int(s_str), min(int(e_str), total_size - 1)
                elif s_str:
                    start = int(s_str)
                    end = total_size - 1
                elif e_str:
                    suffix_len = int(e_str)
                    start = max(0, total_size - suffix_len)
                    end = total_size - 1

                if start >= total_size or start > end:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{total_size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                status = HTTPStatus.PARTIAL_CONTENT

        length = max(0, end - start + 1)
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{total_size}")
        self.end_headers()

        try:
            with file_path.open("rb") as f:
                f.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = f.read(min(262144, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        route = parsed.path

        if route in ("/", "/index.html"):
            self._send_static_file(WEB_DIR / "index.html", "text/html; charset=utf-8")
            return
        if route == "/style.css":
            self._send_static_file(WEB_DIR / "style.css", "text/css; charset=utf-8")
            return
        if route == "/app.js":
            self._send_static_file(WEB_DIR / "app.js", "application/javascript; charset=utf-8")
            return
        if route == "/api/health":
            srv: DurianWebServer = self.server  # type: ignore[assignment]
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "rotation": srv.pipeline.cfg["tracking"],
                    "device": srv.pipeline.device,
                    "models": {
                        "size": "YOLOv8s (durian)",
                        "locule": "YOLO11n (hoc-sr)",
                        "defect": "YOLO26n (gay gai, nam moc, rep sap, thoi hong)",
                    },
                },
            )
            return
        if route.startswith("/media/"):
            parts = [p for p in route[len("/media/") :].split("/") if p]
            if len(parts) != 2:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Đường dẫn media không hợp lệ."})
                return
            job_id, filename = parts[0], _sanitize_filename(parts[1])
            if not JOB_ID_RE.match(job_id):
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "job_id không hợp lệ."})
                return
            srv = self.server  # type: ignore[assignment]
            target = (srv.runs_dir / job_id / "output" / filename).resolve()
            if not str(target).startswith(str(srv.runs_dir.resolve())):
                self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "Truy cập bị từ chối."})
                return
            self._send_media_with_range(target)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Không tìm thấy route: {route}"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        route = parsed.path

        if route == "/api/upload":
            self._handle_upload(parse_qs(parsed.query))
            return
        if route == "/api/analyze":
            self._handle_analyze()
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Không tìm thấy route: {route}"})

    def _handle_upload(self, query: Dict[str, List[str]]) -> None:
        job_id = (query.get("job_id") or [""])[0]
        raw_name = (query.get("filename") or ["upload.mp4"])[0]
        if not JOB_ID_RE.match(job_id):
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "job_id không hợp lệ."})
            return

        safe_name = _sanitize_filename(raw_name)
        ext = Path(safe_name).suffix.lower()
        if ext not in ALLOWED_EXTS:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"ok": False, "error": f"Định dạng '{ext}' không hỗ trợ. Hãy chọn video (.mp4/.mov/.avi) hoặc ảnh (.jpg/.png)."},
            )
            return

        content_length = int(self.headers.get("Content-Length") or 0)
        if content_length <= 0 or content_length > MAX_UPLOAD_BYTES:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"ok": False, "error": f"Kích thước tệp không hợp lệ ({content_length} bytes)."},
            )
            return

        srv: DurianWebServer = self.server  # type: ignore[assignment]
        in_dir = srv.runs_dir / job_id / "input"
        with srv.job_lock:
            if job_id in srv.busy or (in_dir.parent / ".completed").exists():
                self.close_connection = True
                self._send_json(409, {"ok": False, "error": "Phiên đang xử lý hoặc đã hoàn tất."})
                return
            in_dir.mkdir(parents=True, exist_ok=True)
            existing = len(list(in_dir.iterdir()))
            dest = in_dir / f"{existing:03d}_{safe_name}"
            srv.busy.add(job_id)

        try:
            remaining = content_length
            with dest.open("xb") as out:
                while remaining:
                    chunk = self.rfile.read(min(262144, remaining))
                    if not chunk:
                        break
                    out.write(chunk)
                    remaining -= len(chunk)
            if remaining:
                dest.unlink(missing_ok=True)
                self._send_json(400, {"ok": False, "error": "Tệp tải lên không đầy đủ."})
                return
            result = {"ok": True, "job_id": job_id, "saved": dest.name, "bytes": dest.stat().st_size}
        except OSError as exc:
            self._send_json(400, {"ok": False, "error": str(exc)})
            return
        finally:
            with srv.job_lock:
                srv.busy.discard(job_id)
        self._send_json(200, result)

    def _handle_analyze(self) -> None:
        content_length = int(self.headers.get("Content-Length") or 0)
        raw_body = self.rfile.read(content_length) if content_length > 0 else b"{}"
        try:
            body = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"JSON không hợp lệ: {exc}"})
            return

        if not isinstance(body, dict):
            self._send_json(400, {"ok":False,"error":"Cần gửi một đối tượng JSON."})
            return
        job_id = str(body.get("job_id", ""))
        if not JOB_ID_RE.match(job_id):
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "job_id không hợp lệ."})
            return

        srv: DurianWebServer = self.server  # type: ignore[assignment]
        in_dir = srv.runs_dir / job_id / "input"
        out_dir = srv.runs_dir / job_id / "output"
        if not in_dir.is_dir():
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Chưa có tệp đầu vào cho job_id này."})
            return

        try:
            views = body.get("views", srv.pipeline.cfg["sampling"]["num_views"])
            scale = body.get("mm_per_px")
            if scale in ("", None):
                scale = None
            elif isinstance(scale, str):
                scale = float(scale)
            stride = body.get("video_stride", 1)
            if isinstance(stride, str) and stride.isdecimal():
                stride = int(stride)
            confirm = body.get("full_turn_confirmed", srv.pipeline.cfg["fusion"].get("full_turn_confirmed", False))
            closeup = body.get("allow_closeup", False)
            if type(confirm) is not bool or type(closeup) is not bool:
                raise ValueError("Trạng thái tùy chọn không hợp lệ.")
            validate_options(views, scale, stride)
        except (ValueError, TypeError, OverflowError) as exc:
            self._send_json(400, {"ok":False, "error":str(exc)})
            return
        with srv.job_lock:
            if job_id in srv.busy:
                self._send_json(409, {"ok": False, "error": "Phiên đang xử lý."})
                return
            srv.busy.add(job_id)
            (in_dir.parent / ".completed").unlink(missing_ok=True)
        try:
            files = sorted((p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() in ALLOWED_EXTS),
                           key=natural_key)
            if not files:
                raise ValueError("Không có dữ liệu đầu vào.")
            if len(files)>1 and any(p.suffix.lower() not in IMAGE_EXTS for p in files):
                raise ValueError("Chỉ chọn một video hoặc một bộ ảnh.")
            with srv.infer_lock:
                media_res = srv.pipeline.run_with_media(
                    input_path=files[0] if len(files)==1 else in_dir, output_dir=out_dir,
                    num_views=views, mm_per_px=scale, allow_closeup=closeup,
                    video_stride=stride, full_turn_confirmed=confirm)
            report_dict = media_res.report.to_dict()
            report_dict["input_files"] = [f.name for f in files]
            report_json_path = out_dir / "report.json"
            staged = out_dir / "report.tmp"
            staged.write_text(json.dumps(report_dict,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
            staged.replace(report_json_path)
            with srv.job_lock:
                (in_dir.parent / ".completed").touch()
                _prune_old_runs(srv.runs_dir, keep=MAX_KEPT_RUNS)
        except Exception as exc:
            self._send_json(400 if isinstance(exc,ValueError) else 500,
                            {"ok":False,"error":f"Lỗi khi chạy AI: {exc}"})
            return
        finally:
            with srv.job_lock:
                srv.busy.discard(job_id)

        media_url = (
            f"/media/{job_id}/{media_res.annotated_media_path.name}"
            if media_res.annotated_media_path and media_res.annotated_media_path.is_file()
            else None
        )
        strip_url = (
            f"/media/{job_id}/{media_res.debug_strip_path.name}"
            if media_res.debug_strip_path and media_res.debug_strip_path.is_file()
            else None
        )
        self._send_json(
            HTTPStatus.OK,
            {
                "ok": True,
                "job_id": job_id,
                "media_type": media_res.media_type,
                "media_url": media_url,
                "strip_url": strip_url,
                "json_url": f"/media/{job_id}/report.json",
                "report": report_dict,
            },
        )


def _find_free_port(host: str, start_port: int, max_tries: int = 25) -> int:
    if start_port == 0:
        return 0
    for port in range(start_port, start_port + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    raise RuntimeError(f"Không tìm thấy cổng trống trong khoảng {start_port}..{start_port + max_tries - 1}.")


def create_server(
    host: str = "127.0.0.1",
    port: int = 8788,
    pipeline: Optional[Durian360Pipeline] = None,
    runs_dir: Path = RUNS_DIR,
) -> DurianWebServer:
    pipe = pipeline if pipeline is not None else Durian360Pipeline()
    chosen_port = _find_free_port(host, port)
    return DurianWebServer((host, chosen_port), pipeline=pipe, runs_dir=runs_dir)


def main() -> int:
    parser = argparse.ArgumentParser(description="Giao diện Web trực quan hóa 3 mô hình AI phân loại sầu riêng 360°.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8788)
    parser.add_argument("--config", default=str(PKG_ROOT / "config.yaml"))
    parser.add_argument("--no-browser", action="store_true", help="Không tự mở trình duyệt khi khởi động.")
    args = parser.parse_args()

    print("[WebUI] Đang nạp và warm-up cả 3 mô hình YOLO...", flush=True)
    pipeline = Durian360Pipeline(config_path=args.config, warmup=True)
    server = create_server(host=args.host, port=args.port, pipeline=pipeline)
    actual_port = server.server_address[1]
    url = f"http://{args.host}:{actual_port}"
    print(f"[WebUI] Sẵn sàng tại: {url} (Thiết bị: {pipeline.device})", flush=True)

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[WebUI] Đã dừng máy chủ.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
