"""Shared helpers for example scripts: give each model its own output/ subfolder and
mirror everything printed during the run into a report.txt there, so multiple models'
reports can be diffed/compared side by side."""
import contextlib
import os
import sys


def model_output_dir(here: str, name: str) -> str:
    path = os.path.join(here, "output", name)
    os.makedirs(path, exist_ok=True)
    return path


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)

    def flush(self):
        for st in self.streams:
            st.flush()


@contextlib.contextmanager
def tee_report(report_path: str):
    """Mirror stdout to `report_path` for the duration of the block, in addition to the console."""
    with open(report_path, "w") as f, contextlib.redirect_stdout(_Tee(sys.__stdout__, f)):
        yield
