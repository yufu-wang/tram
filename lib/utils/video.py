from glob import glob
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2


def video2frames(vidfile, save_folder):
    """Extract a clip without mixing its frames with an earlier run."""
    folder = Path(save_folder)
    # Detection and SLAM both read every *.jpg in this folder. Stage the
    # replacements until we know the actual number of decoded frames.
    with TemporaryDirectory(dir=folder) as tmp:
        staging = Path(tmp)
        names = []
        cap = cv2.VideoCapture(vidfile)
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                name = f'{len(names):04d}.jpg'
                if not cv2.imwrite(str(staging / name), frame):
                    raise OSError(f'Could not write {name} in {folder}')
                names.append(name)
        finally:
            cap.release()

        if not names:
            raise ValueError(f'No frames decoded from {vidfile}')
        extra = set(glob('*.jpg', root_dir=folder)).difference(names)
        if extra:
            raise ValueError(
                f'{folder} contains {len(extra)} extra JPEG(s) outside '
                f'the {len(names)} decoded frames. Move the previous results aside and retry.'
            )

        for name in names:
            (staging / name).replace(folder / name)
    return len(names)
