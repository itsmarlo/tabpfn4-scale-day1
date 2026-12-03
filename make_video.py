"""Render a short narrated Day 1 results video (Pillow + imageio-ffmpeg)."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).parent
BUILD = ROOT / "video_build"
BUILD.mkdir(exist_ok=True)
NORMAL = "/System/Library/Fonts/Supplemental/Arial.ttf"
BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
NAVY = "#13163f"
PURPLE = "#5546a5"
PINK = "#de6a99"
CREAM = "#faf8f3"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(BOLD if bold else NORMAL, size)


def slide(number: int, title: str, lines: list[str], footer: str) -> None:
    image = Image.new("RGB", (1280, 720), CREAM)
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((70, 55, 1210, 665), radius=28, fill="white")
    draw.rectangle((70, 55, 83, 665), fill=PURPLE)
    draw.text((120, 100), "PRIOR LABS  /  ADVENT DAY 1", font=font(23, True), fill=PURPLE)
    draw.text((120, 158), title, font=font(52, True), fill=NAVY)
    for row, text in enumerate(lines):
        y = 282 + row * 73
        draw.ellipse((125, y + 9, 141, y + 25), fill=PINK)
        draw.text((165, y), text, font=font(31), fill=NAVY)
    draw.text((120, 605), footer, font=font(22), fill=PURPLE)
    draw.text((1125, 605), f"{number} / 5", font=font(22, True), fill=PURPLE)
    image.save(BUILD / f"slide_{number}.png")


slide(1, "How much do more rows help?", [
    "TabPFN-4 on employee attrition",
    "100,000 rows versus the full training pool",
    "One fixed holdout, one estimator per model",
], "A controlled scale comparison")
slide(2, "Same data, same test", [
    "699,689 public Kaggle training rows",
    "10,000 rows held out for both models",
    "Full training pool: 689,689 rows, 27 features",
], "Stratified split  /  seed 42  /  id excluded")
slide(3, "Accuracy improved slightly", [
    "100,000 rows     ROC AUC 0.846076",
    "689,689 rows     ROC AUC 0.847415",
    "Gain: +0.001340 on the same holdout",
], "This is one split, not a private leaderboard result")
slide(4, "Time and API cost rose", [
    "100,000 rows      8.46 s   /   12,000 tokens",
    "689,689 rows    30.79 s   / 245,402 tokens",
    "Client: Apple M5, 16 GB; server GPU unknown",
], "Timings include network transfer and hosted inference")
slide(5, "What the scale bought", [
    "6.9 times more training rows",
    "A small ROC AUC gain, at 3.6 times runtime",
    "Next: repeat splits to check stability",
], "Full code and exact measurements in the repository")

narration = """For Prior Labs Advent Day One, I tested how much TabPFN-4 gains from more training rows on Kaggle's public employee attrition data. I kept one fixed, stratified ten-thousand-row holdout and removed the row ID. Both models used the same twenty-seven features and one estimator. The first saw one hundred thousand rows. The second saw the full remaining training pool of six hundred eighty-nine thousand, six hundred eighty-nine rows. On the shared holdout, ROC AUC rose from zero point eight four six zero seven six to zero point eight four seven four one five, a gain of about zero point zero zero one three four. Fit plus prediction time rose from eight point five to thirty point eight seconds. API use rose from twelve thousand to two hundred forty-five thousand tokens. The client was an Apple M5 MacBook Pro with sixteen gigabytes of memory; Prior Labs does not disclose the hosted server hardware. This is a useful but small gain from one split. A repeated-split study would tell us whether it holds up."""
(BUILD / "narration.txt").write_text(narration)
subprocess.run(
    ["say", "-v", "Samantha", "-r", "165", "-f", str(BUILD / "narration.txt"),
     "-o", str(BUILD / "narration.aiff")],
    check=True,
)
ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
probe = subprocess.run([ffmpeg, "-i", str(BUILD / "narration.aiff")], capture_output=True, text=True)
match = re.search(r"Duration: (\d+):(\d+):(\d+\.\d+)", probe.stderr)
if not match:
    raise RuntimeError("Could not read narration duration")
duration = int(match[1]) * 3600 + int(match[2]) * 60 + float(match[3])
per_slide = (duration + 3) / 5
command = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error"]
for index in range(1, 6):
    command += ["-loop", "1", "-framerate", "10", "-t", str(per_slide),
                "-i", str(BUILD / f"slide_{index}.png")]
command += ["-i", str(BUILD / "narration.aiff"),
            "-filter_complex", "[0:v][1:v][2:v][3:v][4:v]concat=n=5:v=1:a=0[v]",
            "-map", "[v]", "-map", "5:a", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-af", "apad", "-t", str(duration + 3),
            "-movflags", "+faststart", str(ROOT / "day1-explainer.mp4")]
subprocess.run(command, check=True)
print(f"Wrote {ROOT / 'day1-explainer.mp4'} ({duration + 3:.1f} seconds)")
