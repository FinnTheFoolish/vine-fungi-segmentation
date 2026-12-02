import hashlib
import io
import stat
import threading
import time
import warnings
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from vinefungi.data import download as dl


def make_zip(members):
    buf = io.BytesIO()
    with warnings.catch_warnings(), zipfile.ZipFile(buf, "w") as zf:
        warnings.simplefilter("ignore")  # duplicate names are deliberate
        for name, data in members:
            zf.writestr(name, data)
    return buf.getvalue()


GOOD = make_zip([("d/a.txt", "hello"), ("d/b.txt", "world")])
GOOD_SHA = hashlib.sha256(GOOD).hexdigest()


@pytest.fixture
def server():
    """Local server; state.mode picks the behaviour, state.hits counts requests."""

    class State:
        mode, hits, agent = "ok", 0, None

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def do_GET(self):
            State.hits += 1
            State.agent = self.headers["User-Agent"]
            if State.mode == "404":
                self.send_error(404)
                return
            if State.mode == "slow":
                time.sleep(1)
                return
            if State.mode == "chunked-truncated":
                self.protocol_version = "HTTP/1.1"
                self.send_response(200)
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                self.wfile.write(b"64\r\n" + GOOD[:20])
                self.close_connection = True
                return
            self.send_response(200)
            body = GOOD
            if State.mode == "truncated":
                self.send_header("Content-Length", str(len(GOOD)))
            if State.mode.startswith("truncated"):
                body = GOOD[:-30]
            if State.mode == "html":
                body = b"<html>error</html>"
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    State.url = f"http://127.0.0.1:{httpd.server_port}/x.zip"
    yield State
    httpd.shutdown()
    httpd.server_close()


def test_sha256_file(tmp_path):
    p = tmp_path / "f"
    p.write_bytes(GOOD)
    assert dl.sha256_file(p) == GOOD_SHA


def test_check_hash():
    dl.check_hash("a", "a", "n")
    dl.check_hash("a", None, "n")
    with pytest.raises(dl.DownloadError):
        dl.check_hash("a", "b", "n")


def test_download_success_then_no_second_request(server, tmp_path):
    dest = tmp_path / "raw" / "x.zip"
    assert dl.download(server.url, dest, GOOD_SHA) == GOOD_SHA
    assert dest.read_bytes() == GOOD
    assert list(dest.parent.iterdir()) == [dest]
    assert server.agent == dl.USER_AGENT
    assert dl.download(server.url, dest, GOOD_SHA) == GOOD_SHA
    assert server.hits == 1


@pytest.mark.parametrize(
    "mode,sha",
    [
        ("ok", "0" * 64),
        ("truncated", None),
        ("truncated-no-length", None),
        ("chunked-truncated", None),
        ("html", None),
        ("404", None),
        ("slow", None),
    ],
)
def test_download_failure_leaves_nothing(server, tmp_path, mode, sha):
    server.mode = mode
    with pytest.raises(dl.DownloadError):
        dl.download(server.url, tmp_path / "x.zip", sha, timeout=0.3)
    assert list(tmp_path.iterdir()) == []


def test_download_size_cap(server, tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "MAX_DOWNLOAD_BYTES", 10)
    with pytest.raises(dl.DownloadError, match="cap"):
        dl.download(server.url, tmp_path / "x.zip", None)
    assert list(tmp_path.iterdir()) == []


def test_existing_wrong_file_untouched(server, tmp_path):
    dest = tmp_path / "x.zip"
    dest.write_bytes(b"mine")
    with pytest.raises(dl.DownloadError):
        dl.download(server.url, dest, GOOD_SHA)
    assert dest.read_bytes() == b"mine"
    assert server.hits == 0


def test_extract_success_and_refuses_existing(tmp_path):
    z = tmp_path / "x.zip"
    z.write_bytes(GOOD)
    out = tmp_path / "out"
    dl.extract(z, out)
    assert (out / "d/a.txt").read_text() == "hello"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out", "x.zip"]
    with pytest.raises(dl.UnsafeArchiveError, match="exists"):
        dl.extract(z, out)


def symlink_info():
    info = zipfile.ZipInfo("link")
    info.create_system = 3
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    return info


@pytest.mark.parametrize(
    "members,match",
    [
        ([("../evil", "x")], "unsafe path"),
        ([("a/../../evil", "x")], "unsafe path"),
        ([("/abs", "x")], "unsafe path"),
        ([("C:/abs", "x")], "unsafe path"),
        ([("a\\..\\b", "x")], "unsafe path"),
        ([(symlink_info(), "/etc/passwd")], "not a regular"),
        ([("a", "1"), ("a", "2")], "collide"),
        ([("a.png", "1"), ("A.PNG", "2")], "collide"),
        ([("caf\u00e9", "1"), ("cafe\u0301", "2")], "collide"),
        ([("big", "x" * 101)], "exceeds"),
    ],
)
def test_unsafe_members_rejected(tmp_path, members, match):
    z = tmp_path / "x.zip"
    z.write_bytes(make_zip(members))
    with pytest.raises(dl.UnsafeArchiveError, match=match):
        dl.extract(z, tmp_path / "out", max_bytes=100)
    assert list(tmp_path.iterdir()) == [z]


def test_encrypted_member_rejected():
    info = zipfile.ZipInfo("a")
    info.flag_bits |= 0x1
    with pytest.raises(dl.UnsafeArchiveError, match="encrypted"):
        dl.check_members([info])


def test_corrupt_crc_rejected(tmp_path):
    z = tmp_path / "x.zip"
    z.write_bytes(GOOD.replace(b"hello", b"hellX", 1))
    with pytest.raises(dl.UnsafeArchiveError, match="CRC"):
        dl.extract(z, tmp_path / "out")
    assert list(tmp_path.iterdir()) == [z]


def test_not_a_zip_rejected(tmp_path):
    z = tmp_path / "x.zip"
    z.write_bytes(b"nope")
    with pytest.raises(dl.UnsafeArchiveError):
        dl.extract(z, tmp_path / "out")


def test_interrupted_extraction_leaves_nothing(tmp_path, monkeypatch):
    z = tmp_path / "x.zip"
    z.write_bytes(GOOD)

    def interrupt(self, path):
        (path / "half").write_text("x")
        raise KeyboardInterrupt

    monkeypatch.setattr(zipfile.ZipFile, "extractall", interrupt)
    with pytest.raises(KeyboardInterrupt):
        dl.extract(z, tmp_path / "out")
    assert list(tmp_path.iterdir()) == [z]


def test_extract_nested(tmp_path):
    z = tmp_path / "x.zip"
    z.write_bytes(make_zip([("inner.zip", GOOD)]))
    out = tmp_path / "out"
    dl.extract_nested(z, out)
    assert (out / "d/b.txt").read_text() == "world"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out", "x.zip"]
    with pytest.raises(dl.UnsafeArchiveError, match="exists"):
        dl.extract_nested(z, out)


@pytest.mark.parametrize(
    "members",
    [
        [("a.txt", "x")],
        [("a.zip", GOOD), ("b.zip", GOOD)],
        [("inner.zip", make_zip([("../evil", "x")]))],
    ],
)
def test_extract_nested_rejects(tmp_path, members):
    z = tmp_path / "x.zip"
    z.write_bytes(make_zip(members))
    with pytest.raises(dl.UnsafeArchiveError):
        dl.extract_nested(z, tmp_path / "out")
    assert list(tmp_path.iterdir()) == [z]
