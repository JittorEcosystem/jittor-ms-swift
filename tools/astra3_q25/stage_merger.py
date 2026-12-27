"""Generate an isolated Qwen2.5-VL visual profile with the BF16 patch merger."""
import argparse
from pathlib import Path
import shutil

from stage_attention import stage


def stage_merger(dest, video):
    source = Path(__file__).resolve().parent
    stage(dest, video, all_image=not video, all_video=video)
    rms = dest / ('video_visual_rms.py' if video else 'visual_rms.py')
    text = rms.read_text()
    marker = "    compile(patched, str(path), 'exec')"
    inject = r"""    anchor = b'            prefix=f"{prefix}.merger",\n        )\n'
    assert patched.count(anchor) == 1
    enable = (b'        from merge_profile import install as install_merger\n'
              + f'        install_merger(self, {node!r})\n'.encode())
    patched = patched.replace(anchor, anchor + enable)
"""
    assert text.count(marker) == 1
    text = text.replace(marker, inject + marker)
    compile(text, str(rms), 'exec')
    rms.write_text(text)
    op = (source / 'merge.cu').read_text()
    profile = (source / 'merge_profile.py').read_text()
    if not video:
        op = op.replace('n=2691', 'n=729')
        profile = profile.replace('test_qwen2_5_vl_video', 'test_qwen2_5_vl')
        profile = profile.replace('ROWS = 2691', 'ROWS = 729')
        profile = profile.replace('from video_visual_rms', 'from visual_rms')
    (dest / 'merge.cu').write_text(op)
    (dest / 'merge_profile.py').write_text(profile)
    shutil.copyfile(source / 'q25_rms.cu', dest / 'q25_rms.cu')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('dest', type=Path)
    parser.add_argument('profile', choices=['image', 'video'])
    options = parser.parse_args()
    stage_merger(options.dest, options.profile == 'video')
