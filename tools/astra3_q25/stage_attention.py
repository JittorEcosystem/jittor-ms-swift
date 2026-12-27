"""Stage a private first-block attention diagnostic beside its RMSNorm profile."""
from pathlib import Path
import argparse
import shutil

from stage_video import stage as stage_video


def stage(dest, video):
    source = Path(__file__).resolve().parent
    if video:
        stage_video(dest)
        rms = dest / 'video_visual_rms.py'
    else:
        dest.mkdir(parents=True, exist_ok=False)
        rms = dest / 'visual_rms.py'
        shutil.copyfile(source / 'visual_rms.py', rms)
        shutil.copyfile(source / 'image_conv.py', dest / 'image_conv.py')
    for name in ('q25_attention.py', 'visual_attention.cu', 'build_attention.sh'):
        shutil.copyfile(source / name, dest / name)
    text = rms.read_text()
    marker = '    patched = src.replace(marker, change + marker)'
    assert text.count(marker) == 1
    insert = r"""    change += b'        from q25_attention import install as install_visual_attention\n'
    change += f'        install_visual_attention(self, {node!r})\n'.encode()
    grid_marker = b'        hidden_states = x.to(device=self.device, dtype=self.dtype)'
    assert src.count(grid_marker) == 1
    grid_check = (b'        from q25_attention import GRIDS\n'
                  + f'        self.blocks[0].attn._astra_grid_verified = grid_thw is not None and len(grid_thw) == 1 and tuple(grid_thw[0]) == GRIDS[{node!r}]\n'.encode())
    patched = src.replace(marker, change + marker).replace(grid_marker, grid_check + grid_marker)"""
    text = text.replace(marker, insert)
    compile(text, str(rms), 'exec')
    rms.write_text(text)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('dest', type=Path)
    parser.add_argument('--video', action='store_true')
    args = parser.parse_args()
    stage(args.dest, args.video)
