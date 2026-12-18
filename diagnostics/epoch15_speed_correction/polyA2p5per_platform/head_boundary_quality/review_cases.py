"""Index exceptions after scoring, without changing the signal-only quality table."""

import json
import sys
from pathlib import Path

import pandas as pd
from collect import check_output, now, write
from locked import digest, read
from position_stats import model_frame
from stats import NT, PRED


def main():
    """Keep evidence conflicts and timing failures with their original coordinates."""
    start = now()
    src, dest = [check_output(Path(x)) for x in sys.argv[1:3]]
    folder = dest / "quality"
    run = read(folder / "run.json")
    scores = folder / "quality.tsv"
    assert digest(scores) == run["hashes"][scores.name]
    assert digest(src / "holdout.json") == run["hashes"]["holdout.json"]
    q = pd.read_csv(scores, sep="\t")
    frame = model_frame(src)
    assert q.read_id.equals(frame.read_id) and q.read_id.is_unique
    assert q.status.eq("ok").all() and q.level_calibrated.all()
    assert q.level_supported.dtype == bool
    cols = [
        "read_id",
        "file",
        "pod5_file",
        NT,
        "label_source",
        "timing",
        "s_local",
        "prediction_status",
        "failure_reason",
        "shared_status",
        PRED,
    ]
    keep = q.rename(
        columns={"status": "audit_status", "failure_reason": "audit_failure"}
    )
    joined = frame[cols].merge(keep, on="read_id", validate="1:1")
    groups = {
        "positive_unsupported": joined[NT].gt(0) & ~joined.level_supported,
        "zero_conflict": joined[NT].eq(0) & joined.level_supported,
        "timing_failure": joined.timing.ne("ok"),
    }
    counts = {key: int(mask.sum()) for key, mask in groups.items()}
    assert list(counts.values()) == [28, 25, 4]
    cases = pd.concat(
        [joined.loc[mask].assign(review_reason=key) for key, mask in groups.items()]
    )
    assert cases.read_id.is_unique and len(cases) == 57
    path = folder / "review_cases.tsv"
    write(path, cases[["review_reason", *joined.columns]])
    with (folder / "review.json").open("x") as file:
        json.dump(
            dict(
                start=start,
                end=now(),
                script=digest(__file__),
                command=sys.argv,
                quality=digest(scores),
                predictions=digest(src / "predictions.tsv"),
                labels=digest(src / "labels.tsv"),
                counts=counts,
                cases=digest(path),
            ),
            file,
            indent=2,
        )
    print(counts)


if __name__ == "__main__":
    main()
