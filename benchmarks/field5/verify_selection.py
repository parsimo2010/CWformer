"""Verify the complete field study from the development evidence before opening test scores."""

from pathlib import Path
from types import SimpleNamespace

import torch

from neural_decoder import select_field5 as selection
from neural_decoder.checkpoint_io import load_checkpoint
from neural_decoder.continuous_training import RATE, review_sources
from neural_decoder.donor_cache import Donors
from neural_decoder.field5_data import ROOT, SurveyAudio, read
from neural_decoder.field_data import catalog
from neural_decoder.interval_cache import load_bank, registered
from neural_decoder.rf_pairs import sha256
from neural_decoder.train_field5 import ORIGINAL, reference_paths


def check(value, reason):
    if not value:
        raise ValueError(reason)


def check_startup(study):
    report = study["startup_development"]
    check(
        report["catalog"] == ORIGINAL and report["challenge"] == study["inputs"]["stress"],
        "Startup references changed",
    )
    options = report["options"]
    check([o["startup_silence_ms"] for o in options] == [0, 160], "Missing startup comparison")
    for o in options:
        scores = o["scores"]
        for tag in ("natural", "stress"):
            r = scores[tag]
            ref = study["neural"]["development"][tag]
            check(
                (r["characters"], r["clips"]) == (ref["characters"], ref["clips"])
                and r["cer"] == r["edits"] / r["characters"],
                "Inconsistent startup evidence",
            )
        check(
            o["objective"] == 0.7 * scores["natural"]["cer"] + 0.3 * scores["stress"]["cer"],
            "Startup objective changed",
        )
    best = min(
        options,
        key=lambda o: (o["objective"], o["scores"]["natural"]["cer"], o["startup_silence_ms"]),
    )
    check(report["selected"] == best["startup_silence_ms"], "Wrong startup")
    return report["selected"]


def check_winner(study):
    best = min(study["candidates"], key=selection.key)
    check(
        study["neural"] == dict(best, startup_silence_ms=check_startup(study)),
        "Wrong development selection",
    )
    return best


def check_deployment(winner, checkpoint, startup):
    source = load_checkpoint(Path(winner["path"]), mmap=True)
    out = load_checkpoint(checkpoint, mmap=True)
    check(
        set(out)
        == {
            "profile",
            "model_state_dict",
            "step",
            "catalog_sha256",
            "config",
            "source_sha256",
            "decoder_defaults",
        },
        "Unexpected deployment content",
    )
    check(
        out["decoder_defaults"] == dict(beam=1, startup_silence_ms=startup)
        and out["config"] == dict(source["config"], inference_chunk_ms=120)
        and out["source_sha256"] == winner["sha256"]
        and all(source[k] == out[k] for k in ("profile", "step", "catalog_sha256")),
        "Packaged runtime differs from selected checkpoint",
    )
    a, b = source["model_state_dict"], out["model_state_dict"]
    check(
        a.keys() == b.keys()
        and all(
            a[k].dtype == b[k].dtype
            and (not a[k].is_floating_point() or a[k].dtype == torch.float32)
            and torch.equal(a[k], b[k])
            for k in a
        ),
        "Packaged network differs from selection",
    )


def check_progress(recipe, step, stats):
    usage = stats["training_usage"]
    check(usage["updates"] == step and 0 < step <= recipe["steps"], "Invalid recorded updates")
    counts = stats["survey_usage"]
    if recipe.get("surveys"):
        check(
            set(counts) <= recipe["extra_sources"].keys() and sum(counts.values()) > 0,
            "Unknown or empty survey exposure",
        )
    else:
        check(not counts, "Survey exposure in matched original control")
    if step == recipe["steps"] and recipe["arm"] in ("coverage", "inventory"):
        cycles = recipe["cycles"]
        check(
            stats["coverage"]
            == dict(
                full_cycles=cycles, current_batches=0, batches_per_cycle=recipe["survey_batches"]
            )
            and counts == {k: n * cycles for k, n in recipe["extra_sources"].items()},
            "Missing or repeated survey exposure",
        )
        if recipe["arm"] == "inventory":
            check(
                all(
                    usage.get(k, 0) == n
                    for group in ("inventory_expected", "inventory_batches")
                    for k, n in recipe[group].items()
                ),
                "Incomplete original or continuous training",
            )


def check_plan(trajectories):
    for label, trial in trajectories.items():
        recipe = trial["args"]
        # The first matched run predates a configurable save interval.
        interval = recipe.get("save_every", 1500)
        expected = set(range(interval, recipe["steps"], interval))
        expected.add(recipe["steps"])
        check(set(map(int, trial["steps"])) == expected, "Incomplete trajectory for " + label)
    for label in ("base", "measured", "real", "combined"):
        recipe = trajectories[label]["args"]
        check(
            recipe["arm"] == label
            and recipe["steps"] == 4500
            and recipe["seed"] == 586132
            and recipe["lr"] == 9e-6
            and recipe.get("save_every", 1500) == 1500
            and recipe["parent_sha256"] == trajectories["base"]["args"]["parent_sha256"],
            "Matched training schedule changed",
        )
    check(
        any(t["args"]["arm"] == "inventory" for t in trajectories.values()),
        "No completed inventory continuation",
    )


def references(recipe, surveys, banks):
    cfg = SimpleNamespace(**recipe)
    cfg.surveys = [Path(p) for p in cfg.surveys]
    cfg.catalog, cfg.marks = Path(cfg.catalog), Path(cfg.marks)
    check(reference_paths(cfg) == cfg.reference_sha256, "Training reference changed")
    if getattr(cfg, "preload_donors", None):
        directory = Path(cfg.preload_donors)
        if directory not in banks:
            clips, _ = catalog(cfg.catalog)
            Donors(cfg.catalog.parent, clips).load(directory)
            banks[directory] = read(directory / "index.json")
    if getattr(cfg, "preload_intervals", None):
        folder = Path(cfg.preload_intervals)
        if folder not in banks:
            load_bank(folder, registered(review_sources(additional=True)), RATE)
            index = read(folder / "index.json")
            banks[folder] = dict(sha256=index["sha256"], windows=len(index["windows"]))
    if not cfg.surveys:
        return
    withheld = Path(cfg.withhold) if getattr(cfg, "withhold", None) else None
    if cfg.arm in ("inventory", "balanced", "coverage"):
        names = {p.name for p in cfg.surveys}
        spot = "withhold"
        if "hdsdr-extra" in names:
            spot = "withhold-audit"
        if names.intersection(("hdsdr-sweeps", "historical-sweeps")):
            check(
                {"hdsdr-sweeps", "historical-sweeps", "hdsdr-extra"} <= names,
                "Incomplete drift study",
            )
            spot = "withhold-sweeps"
        if "hdsdr-deep" in names:
            check(spot == "withhold-sweeps", "Earlier review exclusions are missing")
            spot = "withhold-deep"
        if "wide" in names:
            check(spot == "withhold-deep", "Earlier review exclusions are missing")
            spot = "withhold-wide"
        if "wide-sweeps" in names:
            check(spot == "withhold-wide", "Earlier review exclusions are missing")
            spot = "withhold-wide-sweeps"
        if "hdsdr-burst" in names:
            check(spot == "withhold-wide-sweeps", "Earlier review exclusions are missing")
            spot = "withhold-burst"
        if "historical-extra" in names:
            check(spot == "withhold-burst", "Earlier review exclusions are missing")
            spot = "withhold-hist"
        if "external" in names:
            check(spot == "withhold-hist", "Earlier review exclusions are missing")
            spot = "withhold-external"
        if "hdsdr-faint" in names:
            check(spot == "withhold-external", "Earlier review exclusions are missing")
            spot = "withhold-faint"
        if "hdsdr-timing" in names:
            check(spot == "withhold-faint", "Earlier review exclusions are missing")
            spot = "withhold-timing"
        if "historical-faint" in names:
            check(spot == "withhold-timing", "Earlier review exclusions are missing")
            spot = "withhold-hist-faint"
        if "historical-timing" in names:
            check(spot == "withhold-hist-faint", "Earlier review exclusions are missing")
            spot = "withhold-hist-timing"
        if "hdsdr-quiet" in names:
            check(spot == "withhold-hist-timing", "Earlier review exclusions are missing")
            spot = "withhold-quiet"
        if "hdsdr-swing" in names:
            check(spot == "withhold-quiet", "Earlier review exclusions are missing")
            spot = "withhold-swing"
        check(
            withheld == Path(f"benchmarks/field5/{spot}.json"), "Missing post-review exclusions"
        )
    key = (tuple(cfg.surveys), withheld)
    if key not in surveys:
        clips, _ = catalog(cfg.catalog)
        data = SurveyAudio(
            cfg.surveys,
            cfg.seed,
            (c.sha for c in clips if c.split in ("train", "valid")),
            frame_budget=cfg.frame_budget,
            withhold=withheld,
        )
        surveys[key] = data.identity, dict(data.by_source), dict(data.dropped)
    check(
        surveys[key] == (cfg.extra_sha256, cfg.extra_sources, cfg.extra_removed),
        "Survey training partition changed",
    )
    if getattr(cfg, "history_rate", 0):
        folder = Path(cfg.history_bank)
        if folder not in banks:
            index = read(folder / "index.json")
            check(sha256(folder / "context.s16") == index["sha256"], "Receiver history changed")
            banks[folder] = index
        history = banks[folder]
        check(
            history["identity"] == cfg.extra_sha256
            and history["sha256"] == cfg.history_sha256
            and history["clips"] == sum(cfg.extra_sources.values()),
            "Receiver context and training data differ",
        )
    if cfg.bank:
        folder = Path(cfg.bank)
        if folder not in banks:
            index = read(folder / "index.json")
            check(sha256(folder / "audio.s16") == index["sha256"], "PCM bank changed")
            banks[folder] = index
        bank = banks[folder]
        check(
            bank["identity"] == cfg.extra_sha256
            and bank["sha256"] == cfg.audio_hash
            and bank["clips"] == sum(cfg.extra_sources.values()),
            "Bank and training data differ",
        )


def verify_study(study, checkpoint):
    torch.set_num_threads(2)
    sets = selection.old_cohorts()
    sets.update(selection.tail_cohorts(ROOT / "hdsdr"))
    check(study["scoring"] == selection.scoring_lock(), "Changed CW scoring contract")
    rules = selection.cw.rules()
    check(
        study["inputs"] == {k: sha256(v[0]) for k, v in sets.items()}
        and study["catalog"] == ORIGINAL
        and study["selection_code"] == sha256(Path(selection.__file__))
        and study["previous_selection"] == sha256(selection.CONTROL),
        "Selection inputs changed",
    )
    prior = read(selection.CONTROL)["candidates"]
    check(len(prior) == 7, "Expected six prior EMA comparisons and incumbent")
    paths = [Path(c["path"]) for c in prior] + sorted((ROOT / "trials").glob("*/ema-*.pt"))
    hashes = {path.as_posix(): sha256(path) for path in paths}
    rows = study["candidates"]
    check(
        len(set(hashes.values())) == len(paths)
        and [r["path"] for r in rows] == list(hashes)
        and [r["sha256"] for r in rows] == list(hashes.values()),
        "Missing or repeated checkpoint",
    )
    trials, candidates, surveys, banks = {}, [], {}, {}
    incumbent = read(selection.V4)["neural"]["sha256"]
    for i, (path, row) in enumerate(zip(paths, rows, strict=True)):
        code = hashes[row["path"]]
        snapshot = load_checkpoint(path, mmap=True, map_location="meta")
        recipe = snapshot["args"]
        check(snapshot["catalog_sha256"] == ORIGINAL, "Wrong catalog")
        check(
            row["mode"] == "greedy"
            and row["value"] == 1
            and row["params"] == sum(p.numel() for p in snapshot["model_state_dict"].values())
            and row["incumbent"] == (code == incumbent)
            and row["profile"] == snapshot["profile"]
            and row["step"] == snapshot["step"]
            and row["arm"] == recipe.get("arm")
            and row["seed"] == recipe.get("seed")
            and row["survey"] == recipe.get("extra_sha256")
            and row["parent"] == recipe.get("parent_sha256"),
            "Checkpoint identity changed",
        )
        metrics = {}
        strict = {}
        changes = {}
        evidence = {}
        for name, items in sets.items():
            identity = selection.identity(name, *items)
            f = ROOT / "development" / code / (identity + ".json")
            evidence[name] = sha256(f)
            data = read(f)
            check(
                data["checkpoint"] == code
                and data["features"] == identity
                and row["predictions"][name] == f.name,
                "Wrong cached development copy",
            )
            check(sha256(items[0]) == rules[name]["manifest"], "Unmatched eligibility")
            metrics[name], strict[name], changes[name] = selection.cw.paired(
                name, items, data["predictions"], rules[name], selection.summarize
            )
        check(
            row["scoring"] == study["scoring"]
            and row["strict"] == dict(development=strict, **selection.objective(strict))
            and changes == row["changes"]
            and metrics == row["development"]
            and all(row[k] == v for k, v in selection.objective(metrics).items()),
            "Inconsistent development scores",
        )
        candidates.append(dict(path=path.as_posix(), sha256=code, predictions=evidence))
        if i < len(prior):
            check(prior[i]["sha256"] == code, "Changed earlier study")
            continue
        label = path.parent.name
        check(
            path.parent == Path(recipe["out"])
            and path.name == f"ema-{row['step']}.pt"
            and hashes.get(Path(recipe["init"]).as_posix()) == row["parent"]
            and row["parent"] != code,
            "Wrong trial path or parent",
        )
        if recipe.get("second_init"):
            second = Path(recipe["second_init"]).as_posix()
            check(
                hashes.get(second) == recipe["second_sha256"]
                and hashes[second] not in (row["parent"], code)
                and 0 < recipe["initial_fraction"] < 1,
                "Inconsistent second parent",
            )
        clean = {k: v for k, v in recipe.items() if k not in ("resume", "cache")}
        if label not in trials:
            references(recipe, surveys, banks)
            trials[label] = dict(args=clean, steps={})
        trial = trials[label]
        check(trial["args"] == clean, "Changed training recipe during trial")
        check_progress(recipe, row["step"], snapshot["validation"])
        trial["steps"][str(row["step"])] = snapshot["validation"]
    check_plan(trials)
    winner = check_winner(study)
    check_deployment(winner, checkpoint, study["neural"]["startup_silence_ms"])
    return dict(
        checkpoint=sha256(checkpoint),
        winner=winner["sha256"],
        candidates=candidates,
        trials=trials,
        banks={p.as_posix(): v for p, v in banks.items()},
    )
