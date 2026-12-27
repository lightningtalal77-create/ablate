"""Drawing, narration and video assembly used by build.py (Windows: built-in speech voices + Edge)."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

W, H = 1920, 1080
BG, CARD, LINE = (15, 20, 25), (23, 30, 39), (42, 51, 64)
FG, DIM = (230, 233, 238), (147, 161, 179)
BLUE, GREEN, AMBER, RED = (124, 178, 255), (95, 224, 143), (255, 200, 87), (255, 123, 134)
FONTS = Path("C:/Windows/Fonts")
EDGE = Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe")


def font(size: int, bold: bool = False, mono: bool = False):
    name = ("consolab.ttf" if bold else "consola.ttf") if mono else ("segoeuib.ttf" if bold else "segoeui.ttf")
    return ImageFont.truetype(str(FONTS / name), size)


def wrap(draw, text: str, f, width: int) -> list[str]:
    lines = []
    for para in text.split("\n"):
        cur = ""
        for word in para.split(" "):
            trial = (cur + " " + word).strip() if cur else word
            if draw.textlength(trial, font=f) <= width:
                cur = trial
            else:
                lines.append(cur)
                cur = word
        lines.append(cur)
    return lines


def text_block(draw, x, y, text, f, fill=FG, width=1680, gap=10) -> int:
    for line in wrap(draw, text, f, width):
        draw.text((x, y), line, font=f, fill=fill)
        y += f.size + gap
    return y


def canvas(title: str, kicker: str = ""):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 10], fill=BLUE)
    y = 70
    if kicker:
        d.text((120, y), kicker.upper(), font=font(30, True), fill=BLUE)
        y += 52
    y = text_block(d, 120, y, title, font(68, True), width=1680)
    return img, d, y + 36


def bullets(title: str, items: list[str], kicker: str = "", foot: str = ""):
    img, d, y = canvas(title, kicker)
    for item in items:
        d.ellipse([124, y + 20, 140, y + 36], fill=BLUE)
        y = text_block(d, 172, y, item, font(40), width=1620) + 24
    if foot:
        text_block(d, 120, H - 130, foot, font(28), fill=DIM)
    return img


def cards(title: str, items: list[tuple[str, str, str, tuple]], kicker: str = "", foot: str = ""):
    """items = (label, big value, small note, colour)."""
    img, d, y = canvas(title, kicker)
    n = len(items)
    cw = (1680 - 36 * (n - 1)) // n
    for i, (label, value, note, colour) in enumerate(items):
        x = 120 + i * (cw + 36)
        d.rounded_rectangle([x, y, x + cw, y + 430], radius=22, fill=CARD, outline=LINE, width=2)
        text_block(d, x + 32, y + 30, label.upper(), font(28, True), fill=DIM, width=cw - 64)
        size = 88
        while size > 36 and d.textlength(value, font=font(size, True)) > cw - 64:
            size -= 4
        d.text((x + 32, y + 130), value, font=font(size, True), fill=colour)
        text_block(d, x + 32, y + 270, note, font(30), fill=FG, width=cw - 64)
    if foot:
        text_block(d, 120, H - 150, foot, font(30), fill=DIM)
    return img


def terminal(title: str, lines: list[str], kicker: str = "", size: int = 27):
    img, d, y = canvas(title, kicker)
    d.rounded_rectangle([90, y, W - 90, H - 60], radius=18, fill=(8, 11, 15), outline=LINE, width=2)
    f = font(size, mono=True)
    yy = y + 24
    for line in lines:
        if yy > H - 110:
            break
        colour = GREEN if line.startswith("$") else FG
        while line and d.textlength(line, font=f) > W - 260:
            line = line[:-1]
        d.text((126, yy), line, font=f, fill=colour)
        yy += size + 9
    return img


def screenshot_html(html: Path, out: Path, width: int = 1280, height: int = 3000) -> Image.Image:
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(EDGE), "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=1.5",
                    f"--window-size={width},{height}", f"--screenshot={out.resolve()}", html.resolve().as_uri()],
                   check=True, capture_output=True, timeout=120)
    return Image.open(out).convert("RGB")


def crop_frame(shot: Image.Image, top: int, title: str = "", kicker: str = "") -> Image.Image:
    """A 16:9 window into a tall page screenshot, starting at pixel row `top`."""
    scale = W / shot.width
    big = shot.resize((W, int(shot.height * scale)), Image.LANCZOS)
    top = max(0, min(int(top * scale), big.height - H))
    frame = big.crop((0, top, W, top + H))
    if title:
        d = ImageDraw.Draw(frame)
        d.rectangle([0, H - 96, W, H], fill=(8, 11, 15))
        d.text((60, H - 76), title, font=font(36, True), fill=BLUE)
    return frame


def speak(text: str, out: Path, voice: str = "Microsoft Zira Desktop", rate: int = 1) -> float:
    out.parent.mkdir(parents=True, exist_ok=True)
    src = out.with_suffix(".txt")
    src.write_text(text, encoding="utf-8")
    ps = ("Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
          f"$s.SelectVoice('{voice}'); $s.Rate = {rate}; $s.SetOutputToWaveFile('{out.resolve()}'); "
          f"$s.Speak([IO.File]::ReadAllText('{src.resolve()}')); $s.Dispose()")
    subprocess.run(["powershell.exe", "-NoProfile", "-Command", ps], check=True, capture_output=True, timeout=180)
    with wave.open(str(out), "rb") as w:
        return w.getnframes() / w.getframerate()


def find_ffmpeg() -> str:
    bundled = sorted((Path(imageio_ffmpeg.__file__).parent / "binaries").glob("ffmpeg*.exe"))
    return str(bundled[0]) if bundled else imageio_ffmpeg.get_ffmpeg_exe()


def make_video(scenes: list[tuple[Image.Image, str]], out: Path) -> float:
    """scenes = (picture, narration). Returns the length in seconds.

    Works in a short temp folder because Windows rejects very long paths."""
    work = Path(tempfile.mkdtemp(prefix="abl"))
    ff = str(work / "ffmpeg.exe")
    shutil.copy(find_ffmpeg(), ff)
    parts, total = [], 0.0
    for i, (img, words) in enumerate(scenes):
        png, wav, mp4 = work / f"s{i:02d}.png", work / f"s{i:02d}.wav", work / f"s{i:02d}.mp4"
        img.save(png)
        dur = speak(words, wav) + 0.6
        subprocess.run([ff, "-y", "-loop", "1", "-framerate", "10", "-i", str(png), "-i", str(wav), "-af", "apad",
                        "-t", f"{dur:.2f}", "-c:v", "libx264", "-tune", "stillimage", "-pix_fmt", "yuv420p",
                        "-c:a", "aac", "-b:a", "128k", "-ar", "44100", str(mp4)], check=True, capture_output=True, timeout=600)
        parts.append(mp4)
        total += dur
    listing = work / "list.txt"
    listing.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in parts), encoding="utf-8")
    joined = work / "video.mp4"
    subprocess.run([ff, "-y", "-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", "-movflags", "+faststart", str(joined)],
                   check=True, capture_output=True, timeout=600)
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(joined, out)
    shutil.rmtree(work, ignore_errors=True)
    return total
