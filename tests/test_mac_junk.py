"""macOS "._name.mp4" companion files (4 KB, no video) must never be treated as
video parts: one of them used to abort a whole multi-part upload from a flash
drive with an ffprobe error."""

from pathlib import Path

import web.app as web_app


def test_mac_junk_name_detection():
    assert web_app._is_mac_junk("._D05_20261201075000.mp4")
    assert web_app._is_mac_junk(r"E:\._D05_20261201075000.mp4")
    assert not web_app._is_mac_junk("D05_20261201075000.mp4")
    assert not web_app._is_mac_junk("my._clip.mp4")


def test_folder_listing_skips_mac_junk(tmp_path: Path):
    (tmp_path / "D05_20261201075000.mp4").write_bytes(b"x" * 100)
    (tmp_path / "._D05_20261201075000.mp4").write_bytes(b"\x00" * 4096)
    (tmp_path / "D05_20261201075000.txt").write_text("log")
    names = [p.name for p in web_app._list_dir_videos(tmp_path)]
    assert names == ["D05_20261201075000.mp4"]
