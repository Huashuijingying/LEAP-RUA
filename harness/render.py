"""Compose a two-view frame with an agent status bar and write video."""
import os
import shutil
import subprocess
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

FONT = '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc'
W, H = 512, 512
BAR = 128

COLORS = {
    'OBSERVE': (52, 152, 219),
    'THINK': (155, 89, 182),
    'COMPOSE': (230, 126, 34),
    'VERIFY': (39, 174, 96),
    'EXECUTE': (192, 57, 43),
    'RECOVER': (230, 190, 30),
    'DECIDE': (41, 128, 185),
    'DONE': (44, 62, 80),
}


class Video:
    """Write JPEG frames first, mux to mp4 on close (survives a kill)."""

    def __init__(self, path, fps=20):
        self.path = path
        self.fps = fps
        self.dir = path + '.frames'
        shutil.rmtree(self.dir, ignore_errors=True)
        os.makedirs(self.dir, exist_ok=True)
        self.font = ImageFont.truetype(FONT, 26)
        self.small = ImageFont.truetype(FONT, 18)
        self.n = 0

    def _compose(self, a, w, phase, detail, step, t):
        canvas = Image.new('RGB', (2 * W, H + BAR), (18, 18, 22))
        canvas.paste(Image.fromarray(a).resize((W, H)), (0, 0))
        canvas.paste(Image.fromarray(w).resize((W, H)), (W, 0))
        d = ImageDraw.Draw(canvas)
        color = COLORS.get(phase, (200, 200, 200))
        d.rectangle([0, H, 2 * W, H + BAR], fill=(24, 24, 30))
        d.rectangle([0, H, 10, H + BAR], fill=color)
        d.text((24, H + 12), phase, font=self.font, fill=color)
        d.text((24, H + 52), detail[:96], font=self.small, fill=(220, 220, 220))
        d.text((24, H + 82), f'step {step}   t={t:5.1f}s   cameras: third-person | wrist',
               font=self.small, fill=(150, 150, 150))
        d.text((W + 16, H + 12), 'third-person', font=self.small, fill=(140, 140, 140))
        return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)

    def frame(self, a, w, phase, detail, step, t, hold=1):
        img = self._compose(a, w, phase, detail, step, t)
        for _ in range(hold):
            cv2.imwrite(os.path.join(self.dir, f'{self.n:05d}.jpg'), img,
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
            self.n += 1

    def close(self):
        if self.n == 0:
            return
        cmd = ['ffmpeg', '-y', '-v', 'error', '-framerate', str(self.fps),
               '-i', os.path.join(self.dir, '%05d.jpg'),
               '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23', self.path]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0:
            shutil.rmtree(self.dir, ignore_errors=True)
        else:
            print('video mux failed:', r.stderr[-300:])
