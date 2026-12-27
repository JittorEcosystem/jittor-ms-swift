"""Stage a private visual attention diagnostic beside its RMSNorm profile."""
from pathlib import Path
import argparse
import shutil

from stage_video import stage as stage_video


def stage(dest, video, video_norm2=False, first_windows=False, image_projection=False,
          all_video=False, all_image=False):
    if all_image:
        if video or all_video or first_windows:
            raise ValueError("Choose the image profile alone")
        image_projection = True
    if all_video:
        if not video or first_windows:
            raise ValueError('Choose a single video block range')
        video_norm2 = True
    if image_projection and video:
        raise ValueError('Image projection is unavailable in the video profile')
    if first_windows and not video_norm2:
        raise ValueError('First-window video probe requires the verified second norm')
    if video_norm2 and not video:
        raise ValueError("The second video norm requires the video profile")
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
    if all_video or all_image:
        directory = 'video_blocks' if all_video else 'image_blocks'
        for name in ('q25_attention.py', 'visual_attention.cu'):
            shutil.copyfile(source / directory / name, dest / name)
    text = rms.read_text()
    if video_norm2:
        first = r'install_video_norm(self.blocks[0].norm1)\n'
        second = r'        install_video_norm(self.blocks[0].norm2)\n'
        assert text.count(first) == 1 and second not in text
        text = text.replace(first, first + second)
    marker = '    patched = src.replace(marker, change + marker)'
    assert text.count(marker) == 1
    insert = r"""    change += b'        from q25_attention import install as install_visual_attention\n'
    change += f'        install_visual_attention(self, {node!r})\n'.encode()
    grid_marker = b'        hidden_states = x.to(device=self.device, dtype=self.dtype)'
    assert src.count(grid_marker) == 1
    grid_check = (b'        from q25_attention import GRIDS\n'
                  + f'        self.blocks[0].attn._astra_grid_verified = grid_thw is not None and len(grid_thw) == 1 and tuple(grid_thw[0]) == GRIDS[{node!r}]\n'.encode())
    patched = src.replace(marker, change + marker).replace(grid_marker, grid_check + grid_marker)"""
    if first_windows or all_video or all_image:
        insert = insert[:insert.index('    grid_marker = ')] + r"""    iteration = (b'        from types import SimpleNamespace as _WindowView\n'
                 b'        if tuple(self.fullatt_block_indexes) != (7, 15, 23, 31):\n'
                 b'            raise ValueError("Unexpected full attention indices")\n'
                 b'        for _index in range(1, 7):\n'
                 b'            _block = self.blocks[_index]\n'
                 b'            install_video_norm(_block.norm1)\n'
                 b'            install_video_norm(_block.norm2)\n'
                 + f'            install_visual_attention(_WindowView(blocks=[_block]), {node!r})\n'.encode())
    change += iteration
    grid_marker = b'        hidden_states = x.to(device=self.device, dtype=self.dtype)'
    assert src.count(grid_marker) == 1
    grid_check = (b'        from q25_attention import GRIDS\n'
                  + f'        _verified = grid_thw is not None and len(grid_thw) == 1 and tuple(grid_thw[0]) == GRIDS[{node!r}]\n'.encode()
                  + b'        for _index in range(7):\n'
                  + b'            self.blocks[_index].attn._astra_grid_verified = _verified\n')
    patched = src.replace(marker, change + marker).replace(grid_marker, grid_check + grid_marker)"""
    if image_projection:
        for name in ('image_projection.py', 'projection.cu'):
            shutil.copyfile(source / name, dest / name)
        pos = insert.index('    iteration = ' if all_image else '    grid_marker = ')
        insert = insert[:pos] + r"""    change += b'        from image_projection import install as install_image_projection\n'
    change += f'        install_image_projection(self, {node!r})\n'.encode()
""" + insert[pos:]
    if all_video or all_image:
        label = 'video' if all_video else 'image'
        text = text.replace('Only the first block in the diagnostic', f'Only the {label} visual blocks')
        insert = insert.replace('range(1, 7)', 'range(1, 32)').replace('range(7)', 'range(32)')
        call = '_WindowView(blocks=[_block]), {node!r})'
        assert insert.count(call) == 1
        insert = insert.replace(call, '_WindowView(blocks=[_block]), {node!r}, full=_index in self.fullatt_block_indexes)')
    if all_image:
        insert = insert.replace('install_video_norm', 'install_image_norm')
        projection = r"""    iteration += f'            install_image_projection(_WindowView(blocks=[_block]), {node!r})\n'.encode()
"""
        insert = insert.replace('    change += iteration', projection + '    change += iteration')
    text = text.replace(marker, insert)
    compile(text, str(rms), 'exec')
    rms.write_text(text)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('dest', type=Path)
    parser.add_argument('--video', action='store_true')
    parser.add_argument('--video-norm2', action='store_true')
    parser.add_argument('--first-windows', action='store_true')
    parser.add_argument('--image-projection', action='store_true')
    parser.add_argument('--all-video', action='store_true')
    parser.add_argument('--all-image', action='store_true')
    args = parser.parse_args()
    stage(args.dest, args.video, args.video_norm2, args.first_windows, args.image_projection, args.all_video, args.all_image)
