#!/usr/bin/env python3

# Copyright 2025 KU Leuven.
# Not released under license. All rights reserved.
#
# Author: Robin Geens <robin.geens@kuleuven.be>
#
# main-tiled-unfused datagen: main-tiled's generator, golden data and memory model (same tensors and TCDM slots).

import importlib.util
import os
import sys

import hjson

_HERE = os.path.dirname(os.path.abspath(__file__))
_MAIN_TILED = os.path.abspath(os.path.join(_HERE, "../../main-tiled/data"))
sys.path.append(os.path.join(_HERE, "../../main/data"))

from datagen_base import DataGeneratorBase  # type: ignore[import]
from datagen_cli import main as datagen_cli_main  # type: ignore[import]

# Load main-tiled's generator by file path (the local file is also named datagen.py).
_spec = importlib.util.spec_from_file_location("_main_tiled_datagen", os.path.join(_MAIN_TILED, "datagen.py"))
_main_tiled_datagen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_main_tiled_datagen)


class DataGenerator(_main_tiled_datagen.DataGenerator):
    # APP_NAME stays "main-tiled": the sbt golden data is main-tiled's

    def __init__(self, **kwargs):
        DataGeneratorBase.__init__(self, self.APP_NAME, **kwargs)
        self.phase1_scalars = {}
        self.phase2_scalars = {}
        for key, value in hjson.loads(self.params_in_path(__file__).read_text()).items():
            self.kwargs.setdefault(key, value)

    def _run_memory_model(self):
        spec = importlib.util.spec_from_file_location("memory_model", os.path.join(_MAIN_TILED, "memory_model.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        from memory_model_base import run_model_from_datagen  # type: ignore[import]

        self.lines_params.append(run_model_from_datagen(mod.build_report, _HERE))


if __name__ == "__main__":
    datagen_cli_main(DataGenerator)
