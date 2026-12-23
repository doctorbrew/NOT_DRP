"""Run PypeIt in a child process with read-only ALFOSC QA taps.

Save the input selection *before* internal B-spline rejection. Neither the final
SKYMODEL nor the EXTRACT bit encodes that selection. Never modify PypeIt arrays.
"""

from pathlib import Path
import hashlib
import json
import sys
import traceback
from unittest.mock import patch
import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(dataset, folder):
    import pypeit
    from pypeit.find_objects import FindObjects
    from pypeit.core import skysub
    from pypeit.scripts.run_pypeit import RunPypeIt

    folder.mkdir(parents=True)
    metadata = dict(
        dataset=str(dataset),
        dataset_sha256=digest(dataset),
        pypeit=pypeit.__version__,
        passes=[],
        errors=[],
    )
    original = FindObjects.global_skysub
    sky = skysub.global_skysub

    def observe(obj, *args, **kwargs):
        def save(image, ivar, *a, **kw):
            try:
                files = obj.sciImg.files
                if len(files) != 1:
                    raise ValueError("No unique exposure")
                source = Path(files[0])
                raw = source.name
                idx = len(metadata["passes"])
                path = folder / f"{source.stem}-{idx:03d}.npz"
                np.savez_compressed(
                    path,
                    sky_input=kw["inmask"].copy(),
                    cosmic=obj.sciImg.select_flag(flag="CR").copy(),
                    image=image,
                    ivar=ivar,
                    good=obj.sciImg.select_flag(invert=True),
                )
                metadata["passes"].append(
                    dict(
                        raw=raw,
                        raw_sha256=digest(source),
                        file=path.name,
                        sha256=digest(path),
                    )
                )
                publish()
            except Exception as exc:
                metadata["errors"].append(str(exc))
            return sky(image, ivar, *a, **kw)

        with patch.object(skysub, "global_skysub", save):
            return original(obj, *args, **kwargs)

    def publish():
        manifest = folder / "capture.json"
        tmp = manifest.with_suffix(".tmp")
        tmp.write_text(json.dumps(metadata, indent=2))
        tmp.replace(manifest)

    try:
        with patch.object(FindObjects, "global_skysub", observe):
            result = RunPypeIt.entry_point()
        metadata["status"] = "complete" if not result else "failed"
        return result
    except BaseException:
        metadata.update(status="failed", failure=traceback.format_exc())
        raise
    finally:
        metadata["products"] = {
            p.name: digest(p) for p in folder.parent.glob("spec2d_*.fits")
        }
        publish()


if __name__ == "__main__":
    destination = Path(sys.argv.pop(1))
    sys.exit(run(Path(sys.argv[1]), destination))
