"""Append command outcomes and refresh the nightly page, preserving command errors."""

from datetime import datetime, timezone
from functools import wraps
import json
import os
from pathlib import Path
import re
import sys
import click


def local_desktop():
    if os.getenv("NOT_DRP_OPEN_LOG") == "0" or any(
        os.getenv(name) for name in ("CI", "SSH_CONNECTION", "SSH_TTY")
    ):
        return False
    return sys.platform in ("darwin", "win32") or bool(
        os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")
    )


def show_report(path, force):
    if __package__:
        from .nightly_log import open_report
    else:
        from nightly_log import open_report

    # Separate CLI processes may finish the same night at the same time.
    marker = path.with_name(".browser-opened")
    try:
        marker.touch(exist_ok=False)
    except FileExistsError:
        if force:
            open_report(path)
        return
    try:
        open_report(path)
    except Exception:
        marker.unlink(missing_ok=True)
        raise


def logged(stage, key, *, auto_open=False):
    def decorate(command):
        @wraps(command)
        def run(*args, **kwargs):
            open_log = kwargs.pop("open_log", None)
            error = ""
            try:
                return command(*args, **kwargs)
            except Exception as exc:
                error = str(exc) or type(exc).__name__
                raise
            finally:
                if not kwargs.get("dry_run") and not kwargs.get("check_only"):
                    try:
                        refresh(stage, kwargs, key, error, auto_open, open_log)
                    except Exception as exc:
                        click.echo(f"Nightly log refresh failed. {exc}", err=True)

        if auto_open:
            return click.option(
                "--open-log/--no-open-log",
                default=None,
                help="Force or suppress opening the nightly log. Defaults to once per night on a local desktop.",
            )(run)
        return run

    return decorate


def refresh(stage, params, key, error, auto_open=False, open_log=None):
    if __package__:
        from .nightly_log import build, publish
    else:
        from nightly_log import build, publish
    args = params[key]
    if not isinstance(args, (list, tuple)):
        args = [args]
    nights = {
        day
        for arg in args
        for day in re.findall(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)", str(arg))
    }
    if key == "raw":
        raw = Path(args[0]).absolute()
        if raw.parent.name != "raw":
            return
        root = raw.parent.parent
        nights = {raw.name}
    else:
        root = Path.cwd()
    root = root.resolve()
    for day in sorted(nights):
        if not (root / "raw" / day).is_dir():
            continue
        now = datetime.now(timezone.utc)
        record = dict(
            root=str(root),
            stage=stage,
            utc=now.strftime("%Y-%m-%d %H:%M:%S"),
            inputs=", ".join(map(str, args)),
            error=error,
            options={k: v for k, v in params.items() if k != key and v is not None},
        )
        if key == "spectra":
            record["output"] = str(Path(params["output"]).resolve())
        dest = root / "QA" / "nightly" / day
        publish(
            dest / "events" / now.strftime("%Y%m%dT%H%M%S%f.json"),
            json.dumps(record, default=str),
        )
        run = None
        if key == "raw":
            run = max((Path(params["output"]) / day).glob("run-*"), default=None)
        options = (
            {"absolute_slit_loss": True}
            if os.getenv("NOT_DRP_ABSOLUTE_SLIT_LOSS") == "1"
            else {}
        )
        path = build(day, root, run=run, **options)
        click.echo(f"Nightly log  {path}")
        if error or not auto_open or open_log is False:
            continue
        if open_log is None and (
            not local_desktop() or (key == "dataset" and "-STD-" in Path(args[0]).name)
        ):
            continue
        try:
            show_report(path, force=open_log)
        except Exception as exc:
            click.echo(f"Could not open nightly log in browser. {exc}", err=True)
