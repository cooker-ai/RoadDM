#!/usr/bin/env python3
from pathlib import Path
import shutil

root = Path(__file__).resolve().parents[1]
output = root.parent / "RoadDM_upload_ready"
archive = shutil.make_archive(str(output), "zip", root.parent, root.name)
print(archive)
