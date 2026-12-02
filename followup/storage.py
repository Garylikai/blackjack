"""Anchor each new task to the completed original study and its verified exports."""

import csv
import gzip
import hashlib
import importlib.metadata
import json
import os
import platform
import tempfile
from dataclasses import asdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

from blackjack_rl.experiments.study import formal_specs, source_hashes

from .design import CONDITIONS, EVAL_ROUNDS, NEURAL, PRIMARY_BUDGET, tasks

ROOT = Path(__file__).resolve().parents[1]
SCIENCE = [
    "eval_episodes",
    "evaluation_transitions",
    "total_net_return",
    "mean_return",
    "actual_transitions",
    "actual_training_episodes",
    "decision_training_episodes",
    "auto_resolved_training_rounds",
    "illegal_action_count",
    "fallback_decision_count",
    *[
        f"{a}_{suffix}"
        for a in ("stand", "hit", "double", "split")
        for suffix in ("count", "legal_opportunity_count")
    ],
    *[f"count_bucket_{b}_visits" for b in range(5)],
]
EVAL_FIELDS = [
    f
    for f in SCIENCE
    if f
    not in (
        "actual_transitions",
        "actual_training_episodes",
        "decision_training_episodes",
        "auto_resolved_training_rounds",
    )
]


def canon(obj):
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def hash_data(obj):
    return hashlib.sha256(canon(obj)).hexdigest()


def file_hash(p):
    with p.open("rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def write_json(path, obj):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(canon(obj))
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp, path)


def software():
    pkgs = (
        "numpy",
        "scipy",
        "gymnasium",
        "torch",
        "stable-baselines3",
        "sb3-contrib",
        "matplotlib",
    )
    return {
        "python": platform.python_version(),
        **{k: importlib.metadata.version(k) for k in pkgs},
    }


def sources():
    # source_hashes also checks that the installed game package agrees with the checkout.
    source = source_hashes()
    for script in ("scripts/compare_blackjack_runs.py", "scripts/verify_results.py"):
        source[script] = file_hash(ROOT / script)
    for p in sorted((ROOT / "followup").iterdir()):
        if p.suffix in (".py", ".sh", ".slurm"):
            source[f"followup/{p.name}"] = file_hash(p)
    return source


def locator(agent, deck, condition, mode, seed):
    return "|".join(map(str, (agent, deck, condition, mode, seed)))


def key_for(task, mode=None):
    return locator(
        task.agent,
        task.deck,
        CONDITIONS[task.condition],
        mode or task.primary_mode,
        task.seed,
    )


def read_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf-8") as h:
        return list(csv.DictReader(h))


def indexed(rows):
    out = {}
    for row in rows:
        k = locator(
            *(
                row[f]
                for f in ("agent", "deck", "condition", "observation_mode", "seed")
            )
        )
        if k in out:
            raise ValueError(f"duplicate primary result: {k}")
        out[k] = row
    return out


def assert_numbers(a, b, fields, where):
    for f in fields:
        if a[f] in (None, "") or b[f] in (None, ""):
            if a[f] in (None, "") and b[f] in (None, ""):
                continue
            raise ValueError(f"{where}: {f} is missing on only one side")
        if float(a[f]) != float(b[f]):
            raise ValueError(f"{where}: {f} differs ({a[f]} versus {b[f]})")


def scientific_signature(path):
    """Ignore only run bookkeeping for the historical comparison. Preserve rows, duplicates, and all outcomes."""
    from scripts.compare_blackjack_runs import IGNORED_FIELDS

    administrative = IGNORED_FIELDS | {
        "blackjack_modules",
        "blackjack_task_offset",
        "execution_cpu_model",
        "execution_package_versions_json",
        "execution_python_version",
        "loadedmodules",
        "slurm_array_task_id",
        "slurm_cpus_per_task",
        "slurm_job_partition",
        "slurm_mem_per_node",
    }
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as h:
        reader = csv.DictReader(h)
        header = reader.fieldnames
        if (
            not header
            or any(not field.strip() for field in header)
            or len(header) != len(set(header))
        ):
            raise ValueError(f"invalid headers: {path}")
        fields = sorted(set(header) - administrative)
        rows = []
        for row in reader:
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"malformed row: {path}")
            rows.append(hashlib.sha256(canon([row[f] for f in fields])).digest())
    digest = hashlib.sha256(canon(fields))
    for item in sorted(rows):
        digest.update(item)
    return {"rows": len(rows), "scientific_sha256": digest.hexdigest()}


def primary_curve_anchors(csv_path):
    expected = {key_for(t) for t in tasks() if t.arm == "long"}
    found = {}
    with csv_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if int(row["checkpoint_decisions"]) != PRIMARY_BUDGET:
                continue
            key = locator(
                *(
                    row[f]
                    for f in ("agent", "deck", "condition", "observation_mode", "seed")
                )
            )
            if key not in expected:
                continue
            if key in found:
                raise ValueError(
                    f"duplicate original 200,000-decision checkpoint: {key}"
                )
            found[key] = {
                k: v
                for k, v in row.items()
                if k in ("checkpoint_decisions", "actual_training_decisions")
                or k.startswith("independent_")
            }
    if found.keys() != expected:
        raise ValueError(
            "missing original 200,000-decision checkpoints for the longer fits"
        )
    return found


def check_curve_prefix(observed, expected):
    """Compare the same checkpoint with the same evaluation seed and the same 2,000 rounds."""
    if observed.keys() != expected.keys():
        raise ValueError("fields in the original and longer-run checkpoints differ")
    for key, v in observed.items():
        old = expected[key]
        if v is None and old == "":
            continue
        if str(v) == old:
            continue
        try:
            if Decimal(str(v)) == Decimal(old):
                continue
        except InvalidOperation:
            pass
        raise ValueError(
            f"longer fit differs at the original 200,000-decision checkpoint: {key}"
        )


def primary_analysis_manifest(primary):
    """Verify the primary tables and plots and tie them to the run's protocol and six inputs."""
    manifest = primary / "analysis/analysis_manifest.json"
    audit = json.loads(manifest.read_text())
    published = json.loads(
        (ROOT / "results/provenance/analysis_manifest.json").read_text()
    )
    for field in ("sha256", "input_sha256"):
        if set(audit[field]) != set(published[field]):
            raise ValueError(f"wrong primary analysis inventory: {field}")
    for name, digest in audit["sha256"].items():
        if file_hash(primary / name) != digest:
            raise ValueError(f"primary analysis output changed: {name}")
    for name, digest in audit["input_sha256"].items():
        p = (
            primary / name
            if name.startswith("protocol/")
            else primary / "exports" / name
        )
        if file_hash(p) != digest:
            raise ValueError(f"primary analysis input changed: {name}")
    return audit


def _verify_model_file(path, expected_hash):
    if (
        not path.is_file()
        or not path.stat().st_size
        or file_hash(path) != expected_hash
    ):
        raise ValueError(f"missing or changed primary fitted model: {path}")


def _install_plan(run, config, anchors, manifest):
    """Finish a partially written plan only when its saved inputs agree and no tasks have started."""
    files = {"anchors.json": anchors, "tasks.json": manifest}
    records = run / "records"
    if (run / "analysis").exists() or (
        records.exists() and (not records.is_dir() or any(records.iterdir()))
    ):
        raise ValueError(
            "task or analysis output exists without its plan; inspect this directory"
        )
    for name, expected in files.items():
        path = run / name
        if path.exists() and (
            not path.is_file() or json.loads(path.read_text()) != expected
        ):
            raise ValueError(f"incomplete plan has different inputs: {name}")
    for name, value in files.items():
        if not (run / name).exists():
            write_json(run / name, value)
    records.mkdir(exist_ok=True)
    # Write the plan last. Until then, no task may use this directory.
    write_json(run / "plan.json", config)


def freeze(run, primary):
    run, primary = run.resolve(), primary.resolve()
    if run == primary or run in primary.parents or primary in run.parents:
        raise ValueError("use separate sibling directories for primary and follow-up")
    primary_analysis_manifest(primary)
    pm = json.loads((primary / "exports/export_manifest.json").read_text())
    comparisons = {}
    for f in (
        "run_results",
        "learning_curves",
        "diagnostic_summary",
        "diagnostic_state_cells",
        "opening_first_action_summary",
        "opening_first_action_states",
    ):
        name = f + ".csv"
        if file_hash(primary / "exports" / name) != pm["sha256"][name]:
            raise ValueError(f"invalid primary export: {name}")
        public_path = ROOT / "results/exports" / (name + ".gz")
        new = scientific_signature(primary / "exports" / name)
        if (
            new != scientific_signature(public_path)
            or new["rows"] != pm["row_counts"][f]
        ):
            raise ValueError(f"scientific values differ from submitted results: {name}")
        comparisons[name] = new
    rows = indexed(read_rows(primary / "exports/run_results.csv"))
    published = indexed(read_rows(ROOT / "results/exports/run_results.csv.gz"))
    specs = {
        locator(s.agent, s.deck, s.condition, s.observation_mode, s.seed): s
        for s in formal_specs()
    }
    if (
        rows.keys() != specs.keys()
        or rows.keys() != published.keys()
        or len(rows) != 1320
    ):
        raise ValueError("primary record set differs from the submitted study")
    curves = primary_curve_anchors(primary / "exports/learning_curves.csv")
    anchors = {}
    for key, row in rows.items():
        assert_numbers(row, published[key], SCIENCE, key)
        s = specs[key]
        rec: dict[str, float | str | None | dict[str, str]] = {
            k: (float(row[k]) if row[k] != "" else None) for k in SCIENCE
        }
        if s.agent in (*NEURAL, "mc", "off_policy_mc", "q_learning", "sarsa"):
            ext = "zip" if s.agent in NEURAL else "json.gz"
            rel = f"models/{s.key}/{s.agent}_final.{ext}"
            digest = row["model_artifact_sha256"]
            if digest != pm["raw_artifact_sha256"][rel]:
                raise ValueError(f"inconsistent primary model hashes: {rel}")
            _verify_model_file(primary / rel, digest)
            rec.update(path=rel, sha256=digest)
        if key in curves:
            rec["primary_200k_curve"] = curves[key]
        anchors[key] = rec
    manifest = [asdict(t) for t in tasks()]
    signature = dict(
        primary_scientific_exports=comparisons,
        primary_analysis_sha256=file_hash(primary / "analysis/analysis_manifest.json"),
        sources=sources(),
        software=software(),
        tasks=hash_data(manifest),
        anchors=hash_data(anchors),
        primary=str(primary),
        eval_rounds=EVAL_ROUNDS,
    )
    config = {**signature, "id": hash_data(signature)}
    run.mkdir(parents=True, exist_ok=True)
    if (run / "plan.json").exists():
        old = load_context(run)
        if old[0] != config:
            raise ValueError("frozen setup differs; use a new run directory")
        return config
    _install_plan(run, config, anchors, manifest)
    return config


def load_context(run):
    cfg = json.loads((run / "plan.json").read_text())
    if cfg["id"] != hash_data({k: v for k, v in cfg.items() if k != "id"}):
        raise ValueError("damaged plan")
    anchors = json.loads((run / "anchors.json").read_text())
    manifest = json.loads((run / "tasks.json").read_text())
    if (
        cfg["sources"] != sources()
        or cfg["software"] != software()
        or cfg["anchors"] != hash_data(anchors)
        or cfg["tasks"] != hash_data(manifest)
        or manifest != [asdict(t) for t in tasks()]
    ):
        raise ValueError(
            "source, software, inputs, or manifest differs from the frozen setup"
        )
    return cfg, anchors


def model_path(cfg, anchor):
    p = Path(cfg["primary"]) / anchor["path"]
    _verify_model_file(p, anchor["sha256"])
    return p
