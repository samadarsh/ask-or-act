"""What the analysis commands say, for the cases users ran into on 1.0.0. No network.

1. thresholds at a loose α: "act on every decision", not "act when confidence ≥ 0".
2. compare/gate on two files with the same name: labels from their parent paths.
3. distinct confidence values: check counts all rows, metrics its test half; say so.
4. unlabelled rows: the full explanation in check, one short line elsewhere.
5. --help groups the commands.
6. gate: an interval wholly on the better side reads "better".
"""

import argparse
import csv
from pathlib import Path

import pytest

from ask_or_act import api, demo
from ask_or_act.cli import COMMAND_GROUPS, build_parser, main

N_BOOT = ["--n-boot", "100"]


def _write(path: Path, overconfidence: float = 1.0) -> Path:
    rows = demo.rows(overconfidence=overconfidence)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


@pytest.fixture(scope="module")
def two(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """v1/preds.csv (the demo's overconfident model) and v2/preds.csv (calibrated)."""
    root = tmp_path_factory.mktemp("files")
    return _write(root / "v1" / "preds.csv", 1.0), _write(root / "v2" / "preds.csv", 0.0)


# 1 -------------------------------------------------------------------------------------


def test_a_loose_alpha_says_act_on_everything_with_the_error_rate(
    two: tuple[Path, Path],
) -> None:
    th = api.find_thresholds(two[0], alpha=0.5)
    assert th.acts_on_everything
    assert th.cal_risk is not None
    text = th.summary()
    assert text.startswith(
        f"Act on every decision: the overall error rate, {th.cal_risk:.1%} on the "
        "calibration half, is already within α = 0.5."
    )
    assert "≥ 0" not in text


def test_a_real_cut_off_still_reads_act_when(two: tuple[Path, Path]) -> None:
    th = api.find_thresholds(two[0], alpha=0.1)
    assert not th.acts_on_everything
    assert th.summary().startswith("Act when confidence ≥ ")


# 2 -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("paths", "labels"),
    [
        (["v1/preds.csv", "v2/preds.csv"], ["v1/preds.csv", "v2/preds.csv"]),
        (["a/x/preds.csv", "b/x/preds.csv"], ["a/x/preds.csv", "b/x/preds.csv"]),
        (["a.csv", "b.csv"], ["a.csv", "b.csv"]),  # different names: unchanged
        (["v1/preds.csv", "v1/preds.csv"], ["preds.csv", "preds.csv"]),  # the same file
        (["v1/a.csv", "v2/a.csv", "v2/b.csv"], ["v1/a.csv", "v2/a.csv", "b.csv"]),
    ],
)
def test_file_labels_add_the_shortest_distinguishing_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, paths: list[str], labels: list[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    assert api.file_labels(paths) == labels


def test_compare_names_same_named_files_by_their_folders(
    two: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["compare", *map(str, two), *N_BOOT, "--color", "never"]) == 0
    out = capsys.readouterr().out
    assert "A = v1/preds, B = v2/preds." in out
    assert "(A)" not in out
    cmp = api.compare(*two, n_boot=100)
    assert cmp.names == ("v1/preds", "v2/preds")


def test_gate_names_same_named_files_by_their_folders(
    two: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    new, base = two[1], two[0]
    args = ["gate", str(new), "--baseline", str(base), *N_BOOT, "--no-record"]
    assert main([*args, "--color", "never"]) == 0
    assert "gate: v2/preds.csv vs baseline v1/preds.csv" in capsys.readouterr().out


# 3 -------------------------------------------------------------------------------------


def test_each_distinct_count_says_which_rows_it_counts(
    two: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    f = str(two[0])
    assert main(["check", f, "--color", "never"]) == 0
    assert "distinct values in all rows" in capsys.readouterr().out
    assert main(["metrics", f, *N_BOOT, "--color", "never"]) == 0
    assert "distinct values in the test half." in capsys.readouterr().out
    assert main(["metrics", f, "--all", *N_BOOT, "--color", "never"]) == 0
    assert "distinct values in all labelled rows." in capsys.readouterr().out


# 4 -------------------------------------------------------------------------------------


def test_unlabelled_rows_are_explained_in_check_and_one_line_elsewhere(
    two: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    f = str(two[0])
    main(["check", f, "--color", "never"])
    assert "500 rows have no human_label: used to estimate coverage only" in (
        capsys.readouterr().out
    )
    main(["metrics", f, *N_BOOT, "--color", "never"])
    err = capsys.readouterr().err
    assert err.splitlines() == [
        "warning: preds.csv: 500 unlabelled rows, not scored (details: ask-or-act check)"
    ]
    main(["compare", *map(str, two), *N_BOOT, "--color", "never"])
    err = capsys.readouterr().err
    assert err.splitlines() == [
        "warning: v1/preds.csv: 500 unlabelled rows, not scored (details: ask-or-act check)",
        "warning: v2/preds.csv: 500 unlabelled rows, not scored (details: ask-or-act check)",
    ]


# 5 -------------------------------------------------------------------------------------


def test_every_command_is_in_exactly_one_help_group() -> None:
    sub = next(a for a in build_parser()._actions if isinstance(a, argparse._SubParsersAction))
    grouped = [name for _, names in COMMAND_GROUPS for name in names]
    assert sorted(grouped) == sorted(sub.choices)
    assert len(grouped) == len(set(grouped))


def test_help_lists_the_commands_by_group(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["--help"])
    out = capsys.readouterr().out
    mine, bench = out.index("\nYour predictions:\n"), out.index("\nBenchmark tooling:\n")
    assert mine < out.index("\n  check  ") < out.index("\n  demo  ") < bench
    assert bench < out.index("\n  data  ") < out.index("\n  audit-redaction  ")
    assert "95% CIs" in out
    assert "usage: ask-or-act [-h] [--version] <command> ..." in out


# 6 -------------------------------------------------------------------------------------


def test_gate_says_better_when_the_whole_interval_is_better(
    two: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    new, base = two[1], two[0]  # v2 is calibrated, v1 overconfident
    args = ["gate", str(new), "--baseline", str(base), *N_BOOT, "--no-record"]
    assert main([*args, "--color", "never"]) == 0
    line = next(x for x in capsys.readouterr().out.splitlines() if "calibration  " in x)
    assert line.endswith("], better")
    # the same files the other way round: the calibration check fails, never "better"
    args = ["gate", str(base), "--baseline", str(new), *N_BOOT, "--no-record"]
    main([*args, "--color", "never"])
    assert "better" not in capsys.readouterr().out
