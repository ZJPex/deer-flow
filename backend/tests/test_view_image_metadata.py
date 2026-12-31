"""Agent-visible image metadata through the existing tool boundary."""

import hashlib
import importlib
import json
import struct
import zlib
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from deerflow.tools.builtins.view_image_tool import view_image_tool


def _image_bytes(image_format="PNG", **kwargs):
    output = BytesIO()
    Image.new("RGB", (13, 7), "red").save(output, format=image_format, **kwargs)
    return output.getvalue()


def _runtime(tmp_path: Path, data: bytes, filename="sample.png"):
    paths = {}
    for name in ("uploads", "outputs", "workspace"):
        directory = tmp_path / name
        directory.mkdir(exist_ok=True)
        paths[f"{name}_path"] = str(directory)
    (tmp_path / "uploads" / filename).write_bytes(data)
    return SimpleNamespace(state={"thread_data": paths}, context={"thread_id": "metadata-test"}, config={})


def test_success_reports_metadata_without_changing_image_state(tmp_path):
    data = _image_bytes()
    runtime = _runtime(tmp_path, data)
    virtual_path = "/mnt/user-data/uploads/sample.png"

    result = view_image_tool.func(runtime=runtime, image_path=virtual_path, tool_call_id="metadata")

    message = result.update["messages"][0]
    prefix, metadata = message.content.split("\n", 1)
    assert prefix == "Successfully read image"
    assert json.loads(metadata) == {"format": "PNG", "mime_type": "image/png", "width": 13, "height": 7, "size_bytes": len(data)}
    assert message.tool_call_id == "metadata"
    assert str(tmp_path) not in message.content
    assert result.update["viewed_images"][virtual_path] == {
        "mime_type": "image/png",
        "size": len(data),
        "actual_path": str(tmp_path / "uploads" / "sample.png"),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def test_rejects_excessive_canvas_without_allocating_pixels(tmp_path):
    data = bytearray(_image_bytes())
    data[16:24] = struct.pack(">II", 8000, 8000)
    data[29:33] = struct.pack(">I", zlib.crc32(data[12:29]))
    result = view_image_tool.func(runtime=_runtime(tmp_path, bytes(data)), image_path="/mnt/user-data/uploads/sample.png", tool_call_id="large-canvas")
    assert "exceeds supported limits" in result.update["messages"][0].content
    assert "viewed_images" not in result.update


def test_rejects_excessive_header_without_reading_image_payload(tmp_path):
    data = _image_bytes("JPEG")
    comment = b"\xff\xfe" + struct.pack(">H", 65535) + b"x" * 65533
    data = data[:2] + comment * 17 + data[2:]
    result = view_image_tool.func(runtime=_runtime(tmp_path, data, "large.jpg"), image_path="/mnt/user-data/uploads/large.jpg", tool_call_id="large-header")
    assert "exceeds supported limits" in result.update["messages"][0].content
    assert "viewed_images" not in result.update


@pytest.mark.parametrize(
    ("image_format", "suffix", "options"),
    [("PNG", "PNG", {}), ("JPEG", "jpg", {}), ("JPEG", "jpeg", {"progressive": True}), ("GIF", "gif", {}), ("WEBP", "webp", {}), ("WEBP", "webp", {"lossless": True})],
)
def test_supported_formats_report_encoded_dimensions_without_loading_pixels(tmp_path, monkeypatch, image_format, suffix, options):
    data = _image_bytes(image_format, **options)
    runtime = _runtime(tmp_path, data, f"sample.{suffix}")

    def forbidden_load(*args, **kwargs):
        raise AssertionError("Metadata inspection must not decode pixels")

    monkeypatch.setattr(Image.Image, "load", forbidden_load)
    result = view_image_tool.func(runtime=runtime, image_path=f"/mnt/user-data/uploads/sample.{suffix}", tool_call_id="formats")
    metadata = json.loads(result.update["messages"][0].content.split("\n", 1)[1])
    assert metadata == {"format": image_format, "mime_type": f"image/{image_format.lower()}", "width": 13, "height": 7, "size_bytes": len(data)}


@pytest.mark.parametrize("image_format", ["GIF", "WEBP"])
def test_animated_image_reports_canvas_not_frame_count(tmp_path, image_format):
    second_frame = Image.new("RGB", (13, 7), "blue")
    data = _image_bytes(image_format, save_all=True, append_images=[second_frame], duration=100, loop=0)
    filename = "animated." + image_format.lower()
    result = view_image_tool.func(runtime=_runtime(tmp_path, data, filename), image_path=f"/mnt/user-data/uploads/{filename}", tool_call_id="animated")
    metadata = json.loads(result.update["messages"][0].content.split("\n", 1)[1])
    assert (metadata["width"], metadata["height"], metadata["size_bytes"]) == (13, 7, len(data))
    assert "frames" not in metadata


def test_exif_orientation_does_not_swap_encoded_dimensions(tmp_path):
    exif = Image.Exif()
    exif[274] = 6
    data = _image_bytes("JPEG", exif=exif)
    result = view_image_tool.func(runtime=_runtime(tmp_path, data, "portrait.jpg"), image_path="/mnt/user-data/uploads/portrait.jpg", tool_call_id="orientation")
    metadata = json.loads(result.update["messages"][0].content.split("\n", 1)[1])
    assert (metadata["width"], metadata["height"]) == (13, 7)


@pytest.mark.parametrize(("suffix", "data"), [("png", b"\x89PNG\r\n\x1a\n"), ("jpg", b"\xff\xd8\xff\xe0broken"), ("gif", b"GIF89a"), ("webp", b"RIFF\x04\x00\x00\x00WEBP")])
def test_magic_bytes_alone_do_not_produce_success(tmp_path, suffix, data):
    filename = f"broken.{suffix}"
    result = view_image_tool.func(runtime=_runtime(tmp_path, data, filename), image_path=f"/mnt/user-data/uploads/{filename}", tool_call_id="broken")
    message = result.update["messages"][0]
    assert message.content.startswith("Error: Invalid image header")
    assert message.tool_call_id == "broken"
    assert str(tmp_path) not in message.content
    assert "viewed_images" not in result.update


@pytest.mark.parametrize("options", [{}, {"lossless": True}, {"save_all": True, "append_images": [Image.new("RGB", (13, 7), "blue")]}])
def test_webp_canvas_limit_is_checked_before_native_decoder(tmp_path, monkeypatch, options):
    data = _image_bytes("WEBP", **options)
    runtime = _runtime(tmp_path, data, "large.webp")
    module = importlib.import_module("deerflow.tools.builtins.view_image_tool")
    monkeypatch.setattr(module, "_MAX_IMAGE_PIXELS", 90)

    def forbidden_open(*args, **kwargs):
        raise AssertionError("Oversized WebP must not construct a decoder")

    monkeypatch.setattr(Image, "open", forbidden_open)
    result = view_image_tool.func(runtime=runtime, image_path="/mnt/user-data/uploads/large.webp", tool_call_id="canvas-limit")
    assert "exceeds supported limits" in result.update["messages"][0].content
    assert "viewed_images" not in result.update


@pytest.mark.asyncio
async def test_async_tool_returns_the_same_metadata(tmp_path):
    data = _image_bytes()
    result = await view_image_tool.coroutine(runtime=_runtime(tmp_path, data), image_path="/mnt/user-data/uploads/sample.png", tool_call_id="async-metadata")
    message = result.update["messages"][0]
    assert message.tool_call_id == "async-metadata"
    assert json.loads(message.content.split("\n", 1)[1])["width"] == 13


def test_metadata_describes_remote_bytes_instead_of_stale_host_copy(tmp_path, monkeypatch):
    remote_data = _image_bytes()
    output = BytesIO()
    Image.new("RGB", (2, 3)).save(output, format="PNG")
    runtime = _runtime(tmp_path, output.getvalue())
    runtime.state["sandbox"] = {"sandbox_id": "remote"}
    remote = SimpleNamespace(id="remote", download_file=lambda path: remote_data)
    provider = SimpleNamespace(get=lambda sandbox_id: remote)
    monkeypatch.setattr("deerflow.sandbox.sandbox_provider.get_sandbox_provider", lambda: provider)

    result = view_image_tool.func(runtime=runtime, image_path="/mnt/user-data/uploads/sample.png", tool_call_id="remote-metadata")

    metadata = json.loads(result.update["messages"][0].content.split("\n", 1)[1])
    assert (metadata["width"], metadata["height"], metadata["size_bytes"]) == (13, 7, len(remote_data))
    state = result.update["viewed_images"]["/mnt/user-data/uploads/sample.png"]
    assert state["sha256"] == hashlib.sha256(remote_data).hexdigest()
    assert state["source_sandbox_id"] == "remote"
