from torchaudio.io import StreamReader, StreamWriter
from torch.cuda import is_available as cia
from torchaudio.utils import ffmpeg_utils
import torchvision.transforms as tf
import torch.multiprocessing as mp
import torch.nn.functional as F
from datetime import datetime
from torch import nn as nn
from tqdm import tqdm
import subprocess
import ffmpeg
import torch
import json
import time
import re

import matplotlib.pyplot as plt

class Timer():
    def __init__(self, filename):
        self.data = {
            'results': {},
            'data': []
        }
        self.filename = filename
        self.temp = None

    def start(self, name: str):
        name = name.lower().replace(' ', '_')
        if self.temp:
            self.data['data'][-1][self.temp] = time.perf_counter() - self.data['data'][-1][self.temp]
        else:
            self.data['data'].append({})
        self.temp = name
        self.data['data'][-1][self.temp] = time.perf_counter()

    def stop(self):
        self.data['data'][-1][self.temp] = time.perf_counter() - self.data['data'][-1][self.temp]
        self.temp = None
        self.data['data'][-1]['TOTAL'] = sum(self.data['data'][-1].values())

    def save(self):
        for key in self.data['data'][0].keys():
            try:
                self.data['results']['av_' + key] = sum([data[key] for data in self.data['data']]) / len(self.data['data'])
            except KeyError:
                print('KeyError, continue...')
        PATH = f'{self.filename}.json'
        with open(PATH, 'w', encoding='utf-8') as f:
            f.write(json.dumps(self.data, ensure_ascii=False))

class SRVGGNetCompact(nn.Module):
    def __init__(self, anime: bool) -> None:
        super(SRVGGNetCompact, self).__init__()

        ilayer = nn.Sequential(nn.Conv2d(3, 64, 3, 1, 1),
                               nn.PReLU(64))
        hlayer = nn.Sequential(nn.Conv2d(64, 64, 3, 1, 1),
                               nn.PReLU(64))
        olayer = nn.Sequential(nn.Conv2d(64, 48, 3, 1, 1))

        self.upsampler = nn.PixelShuffle(4)

        self.body = nn.ModuleList()
        self.body.extend(ilayer)
        for _ in range(16 if anime else 32):
            self.body.extend(hlayer)
        self.body.extend(olayer)

    def forward(self, x):
        out = x
        for body in self.body:
            out = body(out)

        return self.upsampler(out) + F.interpolate(x, scale_factor=4, mode='nearest')

class VideoStream():
    def __init__(self, settings: dict) -> None:
        self.batch: int = settings['batch']
        self.probe: list = ffmpeg.probe(settings['input'])
        self.device = torch.device(f'cuda:{settings["gpu"]}' if cia() else 'cpu')
        vs: dict = [stream for stream in self.probe['streams'] if stream['codec_type'] == 'video'][0]

        match vs['codec_name']:
            case 'h264':
                vs['decoder'] = 'h264'
                vs['encoder'] = 'libx264'
            case 'hevc':
                vs['decoder'] = 'hevc'
                vs['encoder'] = 'libx265'
            case _:
                raise AttributeError('Unsupported codec')    # TODO: Replace with UI

        for key, value in vs.items():
            setattr(self, key, value)

        match self.codec_name:
            case 'h264':
                self.nb_frames = int(self.nb_frames)
            case 'hevc':
                sec = (datetime.strptime(self.tags['DURATION'][:-3], '%H:%M:%S.%f') - datetime(1900, 1, 1)).total_seconds()
                fps = eval(self.avg_frame_rate)
                self.nb_frames = int(sec * fps)
            case _:
                self.nb_frames = 1

        self.video_input = (
            ffmpeg
            .input(settings['input'])
            .output('pipe:', format='rawvideo', pix_fmt='rgb24', loglevel='error')
            .run_async(pipe_stdin=True, pipe_stdout=True)
        )
        
        self.video_output = (
            ffmpeg
            .input('pipe:', format='rawvideo', pix_fmt='rgb24',
                   s=f'{settings["scale"][0]}x{settings["scale"][1]}', 
                   framerate=eval(self.r_frame_rate))
            .output(settings['output'], pix_fmt=self.pix_fmt,
                    vcodec=self.encoder, loglevel='error')
            .overwrite_output()
            .run_async(pipe_stdin=True, pipe_stdout=True)
        )

    def __len__(self) -> int:
        return self.nb_frames
    
    def getframes(self) -> torch.Tensor:
        in_bytes = self.video_input.stdout.read(self.batch * self.width * self.height * 3)

        if not in_bytes:
            return None

        return (
            torch
            .frombuffer(in_bytes, dtype=torch.uint8)
            .to(device=self.device)
            .reshape([self.batch, self.height, self.width, 3])
            .float()
            .permute(0, 3, 1, 2)
        ) / 255

    def setframes(self, frames: torch.Tensor, scale: list) -> None:
        res = tf.Resize((scale[1], scale[0]))
        
        self.video_output.stdin.write((
            res((frames * 255)
                .clamp_(0, 255)
                .byte())
            .permute(0, 2, 3, 1)
            .contiguous()
            .cpu()
            .numpy()
        ))
    
    def close(self):
        self.video_input.stdout.close()
        self.video_output.stdin.close()
        self.video_input.wait()
        self.video_output.wait()

# /// UNDER CONSTRUCTION! /// UNDER CONSTRUCTION! /// UNDER CONSTRUCTION! /// UNDER CONSTRUCTION! /// UNDER CONSTRUCTION! ///
'''
@torch.no_grad()
def process_frame(vs: VideoStream, device: torch.DeviceObjType, previous_iteration: mp.Process = None) -> None:
    out_frame.append(model(in_frame))
    del in_frame

    vs.setframes(out_frame[0], settings['scale'])
    del out_frame[0]

    in_frame = vs.getframes().to(device, dtype=torch.float32)

    torch.cuda.synchronize(DEVICE)
    pbar.update(settings['batch'])
'''
# /// UNDER CONSTRUCTION! /// UNDER CONSTRUCTION! /// UNDER CONSTRUCTION! /// UNDER CONSTRUCTION! /// UNDER CONSTRUCTION! ///

@torch.no_grad()
def main():
    # Loading parameters
    try:
        settings = json.load(open('settings.json', encoding='utf-8'))
    except FileNotFoundError:
        settings = {
            'batch': 4,
            'background': 0,
            'advanced': False,
            'scale': [1920, 1080],
            'fps': 0,
            'model': 'realesr-general-x4v3',
            'fe': True,
            'denoice': 0,
            'codec': '',
            'nvenc': True,
            'tat': False,
            'gpu': 0,
            'anime': False,
            'input': 'test/Kusuriya no Hitorigoto 6.mkv',        # TODO: Replace with UI
            'output': 'test/Kusuriya no Hitorigoto 6 (4k).mkv'
        }
        with open('settings.json', 'w', encoding='utf-8') as f:
            f.write(json.dumps(settings, ensure_ascii=False))

    DEVICE = torch.device(f'cuda:{settings["gpu"]}' if cia() else 'cpu')
    
    vs = VideoStream(settings)

    # Loading model
    model = SRVGGNetCompact(settings['anime'])
    MODEL_PATH = 'bin/models/realesr-animevideov3.pth' if settings['anime'] else 'bin/models/realesr-general-x4v3.pth'
    loadnet = torch.load(MODEL_PATH, map_location=torch.device('cpu'))
    KEYNAME = 'params_ema' if 'params_ema' in loadnet else 'params'
    model.load_state_dict(loadnet[KEYNAME], strict=True)
    model.eval()
    model = model.to(DEVICE)

    timer = Timer(settings['input'].split('\\')[-1].split('.')[0])

    pbar = tqdm(total=vs.nb_frames, unit='frame', desc='inference')

    for _ in range(0, 20, vs.batch):#vs.nb_frames
        timer.start('Reading')

        in_frame = vs.getframes()

        timer.start('Start generating')

        out_frame = model(in_frame)
        del in_frame
        torch.cuda.synchronize(DEVICE)

        timer.start('Writing')

        vs.setframes(out_frame, settings['scale'])
        del out_frame

        pbar.update(vs.batch)

        timer.stop()

    timer.save()
    vs.close()

if __name__ == '__main__':
    main()
