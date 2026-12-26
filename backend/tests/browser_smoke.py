"""独立 Edge/Chromium 配置，模拟 SillyTavern 事件，走真实浏览器、后端和 Milvus。"""

import os
import shutil
import socket
import subprocess
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from threading import Thread

import uvicorn

import main
from launcher import ROOT, install_extension
from tests.api_smoke import isolated_api

results = Queue()


class Page(SimpleHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/result":
            self.send_error(404)
            return
        results.put(self.rfile.read(int(self.headers["Content-Length"])).decode())
        self.send_response(204)
        self.end_headers()


def run():
    browser = (
        os.getenv("ST_RAG_BROWSER")
        or shutil.which("chromium")
        or (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    )
    with isolated_api() as name, TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        root = Path(directory)
        extensions = root / "public/scripts/extensions"
        extensions.mkdir(parents=True)
        install_extension(root)
        web = extensions / "third-party/ST_RAG_Chinese"
        shutil.copyfile(ROOT / "tests/browser-smoke.html", web / "index.html")
        handler = partial(Page, directory=str(web))
        with ThreadingHTTPServer(("127.0.0.1", 0), handler) as site, socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            api = uvicorn.Server(uvicorn.Config(main.app, proxy_headers=False, log_level="warning"))
            worker = Thread(target=api.run, kwargs={"sockets": [sock]}, daemon=True)
            worker.start()
            Thread(target=site.serve_forever, daemon=True).start()
            try:
                deadline = time.monotonic() + 10
                while not api.started:
                    if not worker.is_alive() or time.monotonic() > deadline:
                        raise RuntimeError("测试服务未能启动")
                    time.sleep(0.05)
                url = f"http://127.0.0.1:{site.server_port}/?port={sock.getsockname()[1]}&name={name}"
                with subprocess.Popen(
                    [
                        browser,
                        "--headless",
                        "--no-first-run",
                        "--disable-background-networking",
                        f"--user-data-dir={root / 'profile'}",
                        url,
                    ],
                    stderr=subprocess.DEVNULL,
                ) as process:
                    try:
                        result = results.get(timeout=75)
                        if result != "ok":
                            raise AssertionError(result)
                        print("Browser smoke passed", name)
                    finally:
                        process.terminate()
            finally:
                site.shutdown()
                api.should_exit = True
                worker.join(timeout=30)


if __name__ == "__main__":
    run()
