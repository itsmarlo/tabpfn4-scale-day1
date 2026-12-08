"""Render a short narrated Day 1 update with the paired comparison plot."""

from pathlib import Path
import os
import re
import shutil
import subprocess
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).parent
BUILD = ROOT / 'day1-video-build'
BUILD.mkdir(exist_ok=True)
FONT = '/System/Library/Fonts/Supplemental/Arial.ttf'
BOLD = '/System/Library/Fonts/Supplemental/Arial Bold.ttf'
NAVY, PURPLE, PINK, CREAM = '#13163f', '#5546a5', '#de6a99', '#faf8f3'


def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else FONT, size)


def base(number, title):
    image = Image.new('RGB', (1280, 720), CREAM)
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((45, 40, 1235, 680), radius=25, fill='white')
    draw.rectangle((45, 40, 57, 680), fill=PURPLE)
    draw.text((95, 78), 'PRIOR LABS  /  ADVENT DAY 1', font=font(22, True), fill=PURPLE)
    draw.text((95, 132), title, font=font(44, True), fill=NAVY)
    draw.text((1130, 625), f'{number} / 4', font=font(21, True), fill=PURPLE)
    return image, draw


def lines(number, title, bullets, footer):
    image, draw = base(number, title)
    for i, line in enumerate(bullets):
        y = 265 + 78*i
        draw.ellipse((100, y+10, 117, y+27), fill=PINK)
        draw.text((140, y), line, font=font(30), fill=NAVY)
    draw.text((95, 624), footer, font=font(21), fill=PURPLE)
    image.save(BUILD / f'slide_{number}.png')

lines(1, 'Same rows, two model versions', [
    'Employee attrition: 699,689 public rows',
    '100k vs 689,689 training rows',
    'TabPFN-3.5 vs TabPFN-4, three paired splits',
], 'The same 10,000 held-out rows per seed')
lines(2, 'An honest scale comparison', [
    'TabPFN-4 had higher AUC in all six pairs',
    'Average AUC gap: +0.00084 to +0.00095',
    'Small gains, with variation across splits',
], 'Both versions fit this entire dataset')
image, draw = base(3, 'AUC gap and full-row runtime')
plot = Image.open(ROOT / 'day1-comparison.png').convert('RGB')
plot.thumbnail((1100, 440))
image.paste(plot, ((1280-plot.width)//2, 190))
draw.text((95, 624), 'Client wall time includes network and hosted compute', font=font(21), fill=PURPLE)
image.save(BUILD / 'slide_3.png')
lines(4, 'What the extra rows bought', [
    'Full-row 4: 27 seconds on average',
    'Full-row 3.5: 152 seconds on average',
    'TabPFN-4 used twice the quoted API credits',
], 'This tests shared capacity, not the 10M-row limit')

narration = '''For Prior Labs Advent Day One, I revisited the employee attrition scale test. I compared TabPFN three point five and TabPFN four on exactly the same ten-thousand-row holdout for each of three random seeds. Each version saw one hundred thousand rows, then the full remaining training pool of nearly six hundred ninety thousand rows. TabPFN four had higher A U C in all six matched comparisons, but the gains were small: about eight to ten ten-thousandths on average. The plot shows each paired A U C gap on the left. On the right, the full-row runs took about one hundred fifty-two seconds for three point five, versus twenty-seven seconds for four, including network and hosted server time. TabPFN four was faster here, but used twice the quoted A P I credits. Both models can fit all these rows. This experiment measures quality and runtime within their shared capacity; it does not demonstrate the ten-million-row context limit. The repository has the exact results and one command to rerun all twelve cases.'''
(BUILD / 'narration.txt').write_text(narration)
subprocess.run(['say','-v','Samantha','-r','165','-f',str(BUILD/'narration.txt'),'-o',str(BUILD/'narration.aiff')],check=True)
ffmpeg = os.environ.get('FFMPEG_BIN') or shutil.which('ffmpeg')
if not ffmpeg:
    import imageio_ffmpeg
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
probe = subprocess.run([ffmpeg,'-i',str(BUILD/'narration.aiff')],capture_output=True,text=True)
match = re.search(r'Duration: (\d+):(\d+):(\d+\.\d+)',probe.stderr)
if not match: raise RuntimeError('Could not read narration duration')
duration = int(match[1])*3600 + int(match[2])*60 + float(match[3])
per_slide = (duration+3)/4
command=[ffmpeg,'-y','-hide_banner','-loglevel','error']
for i in range(1,5):
    command += ['-loop','1','-framerate','10','-t',str(per_slide),'-i',str(BUILD/f'slide_{i}.png')]
command += ['-i',str(BUILD/'narration.aiff'),'-filter_complex','[0:v][1:v][2:v][3:v]concat=n=4:v=1:a=0[v]','-map','[v]','-map','4:a','-c:v','libx264','-pix_fmt','yuv420p','-c:a','aac','-b:a','128k','-af','apad','-t',str(duration+3),'-movflags','+faststart',str(ROOT/'day1-explainer-v2.mp4')]
subprocess.run(command,check=True)
print(f'Wrote {ROOT / "day1-explainer-v2.mp4"} ({duration+3:.1f} seconds)')
