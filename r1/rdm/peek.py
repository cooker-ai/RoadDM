"""Contact sheet of the first generated images of a set (early visual check of the camera viewpoint).
usage: python -m rdm.peek SET [SET ...]   ->  RESULTS/peek/<set>.jpg"""
import sys

from PIL import Image

from . import config as C


def main(argv):
    for name in argv:
        src = C.ART / "gen" / name
        ims = [src / f"{i}.jpg" for i in range(12) if (src / f"{i}.jpg").exists()]
        if not ims:
            continue
        t = 256
        sheet = Image.new("RGB", (6 * t, 2 * t))
        for k, p in enumerate(ims):
            sheet.paste(Image.open(p).convert("RGB").resize((t, t)), ((k % 6) * t, (k // 6) * t))
        out = C.RESULTS / "peek" / f"{name.replace('/', '__')}.jpg"
        out.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(out, quality=88)
        print("[peek]", out, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
