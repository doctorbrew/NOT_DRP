import tempfile, contextlib
from pathlib import Path
from astropy.io import fits


@contextlib.contextmanager
def compatible(f, m):
    with tempfile.TemporaryDirectory() as tmp:
        img = f["image"]
        with fits.open(img) as h:
            table = h["DET01-WAVESOL"]
            if (
                "SpatOrderID" not in table.columns.names
                and "SpatID" in table.columns.names
                and "mesured_fwhm" in table.columns.names
                and h[0].header["VERSPYP"] == "1.14.0"
            ):
                m["schema"] = "1.14 column aliases"
                table.columns.change_name("SpatID", "SpatOrderID")
                table.columns.change_name("mesured_fwhm", "measured_fwhm")
                img = Path(tmp) / img.name
                h.writeto(img)
            else:
                m["schema"] = "native"
        spec = f["spec"]
        with fits.open(spec) as one:
            if one[0].header["VERSPYP"] == "1.14.0":
                for obj in one[1:]:
                    if obj.name.startswith("SPAT") and "BOX_R_PIX" not in obj.header:
                        obj.header["HIERARCH BOX_R_PIX"] = obj.header["BOX_RADIUS"]
                spec = Path(tmp) / spec.name
                one.writeto(spec)
        yield dict(f, image=img, spec=spec)
