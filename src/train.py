"""Train the three utterance classifiers on all labeled turns and save them to models/.

Cross-validated evaluation lives in :mod:`src.evaluate`; this script produces the
final models shipped with the app (trained on all 790 labeled turns).

Usage:  python -m src.train
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.common import text_model as tm

LABELS = Path(__file__).resolve().parents[1] / "data" / "labels" / "utterances.csv"


def main() -> None:
    """Fit and save the profane / disclosure / verification models."""
    df = pd.read_csv(LABELS)
    frame = tm.frame_from_labels(df)
    for kind in tm.KINDS:
        y = df[tm.LABEL_COLUMN[kind]].to_numpy()
        pipe = tm.fit(kind, frame, y)
        path = tm.save_model(kind, pipe, n_train=len(df))
        print(f"{kind:13s} positives={int(y.sum()):3d}/{len(y)}  -> {path.relative_to(path.parents[1])} "
              f"({path.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
