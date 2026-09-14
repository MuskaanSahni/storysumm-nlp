"""Build a demo PDF from synthetic data, to check layout without the datasets.

    python -m hti_lab4.tests.make_demo_report /tmp/demo

The numbers in the resulting PDF are meaningless - it is a layout smoke test.
Every page, table and figure of the real report is exercised.
"""

from __future__ import annotations

import os
import sys
import tempfile

from hti_lab4.config import DLConfig, Paths, RunConfig
from hti_lab4.data import load_ckplus
from hti_lab4.run_all import run
from hti_lab4.tests.test_pipeline_integration import (
    make_ckplus_csv,
    make_fer_tree,
    make_openface_csv,
)


def main(out_dir: str) -> str:
    tmp = tempfile.mkdtemp(prefix="hti4_demo_")
    csv = os.path.join(tmp, "ckextended.csv")
    make_ckplus_csv(csv)
    ds, _ = load_ckplus(csv)
    openface = os.path.join(tmp, "openface.csv")
    make_openface_csv(openface, ds.names)
    fer = make_fer_tree(os.path.join(tmp, "fer2013"))

    cfg = RunConfig(
        paths=Paths(ckplus_csv=csv, fer2013_root=fer, output_dir=out_dir),
        dl=DLConfig(epochs=2, batch_size=16, early_stopping_patience=2),
    )
    return run(cfg, facs_backend="openface", openface_csv=openface,
               num_workers=0, verbose=False)


if __name__ == "__main__":
    print(main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/hti4_demo_out"))
