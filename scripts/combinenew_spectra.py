#!/usr/bin/env python
"""Compatibility entry point for the former single-spectrum helper.

PypeIt 3.0 handles one or more exposures through the standard coadd command,
preserving its output data model, masks, and provenance.
"""
from combine_spectra import main


if __name__ == '__main__':
    main()
