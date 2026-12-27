"""Stage the authorized video-only variant in a separate scratch directory."""
from pathlib import Path
import argparse


def stage(dest):
    base = Path(__file__).resolve().parent
    dest.mkdir(parents=True, exist_ok=False)
    for name in ('image_conv.py', 'visual_rms.py'):
        source = (base / name).read_text()
        assert source.count("::test_qwen2_5_vl'") == 1
        source = source.replace("::test_qwen2_5_vl'", "::test_qwen2_5_vl_video'")
        source = source.replace('image profile', 'video profile').replace('image overlay', 'video overlay')
        if name == 'visual_rms.py':
            source = source.replace('image activations', 'video activations')
            source = source.replace('from visual_rms import', 'from video_visual_rms import')
            source = source.replace(r'        install_image_norm(self.blocks[0].norm2)\n', '')
            source = source.replace('image_norm', 'video_norm')
            assert 'norm2' not in source and source.count('self.blocks[0].norm1') == 1
        compile(source, name, 'exec')
        (dest / ('video_' + name)).write_text(source)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('dest', type=Path)
    stage(parser.parse_args().dest)
