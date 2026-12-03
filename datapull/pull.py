"""The pull: plan the requests, skip what is stored, fetch, stamp, write, record.
Tasks run one at a time, or several at once with only the main thread recording."""
import collections
import concurrent.futures
import datetime
import itertools
import time
from dataclasses import dataclass
from pathlib import Path

from datapull import client, datasets, storage, trading_calendar
from datapull.trading_calendar import Session

MODES = ("current", "history", "update")
SUMMARY_COUNTS = ("ok", "empty", "error", "skipped as stored", "skipped as empty before")
# Options Pro allows 8 requests in flight
MAX_WORKERS = 8


@dataclass(frozen=True)
class Task:
    """One call to make: one pull entry and symbol on one session."""
    session: Session
    entry: dict
    symbol: str
    asset: str
    name: str


def _sessions(mode: str, start, end, latest: Session) -> list[Session]:
    """The run's sessions: the latest completed one, START to END, or START to the latest completed one."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if mode == "current":
        return [latest]
    start_day = trading_calendar.parse_date(start)
    end_day = latest.date if mode == "update" else trading_calendar.parse_date(end)
    end_label = "the latest completed session" if mode == "update" else "END"
    if start_day > end_day:
        raise ValueError(f"START {start_day} is after {end_label} {end_day}")
    if end_day > latest.date:
        raise ValueError(f"END {end_day} is after the latest completed session {latest.date}")
    sessions = trading_calendar.sessions_between(start_day, end_day)
    if not sessions:
        raise ValueError(f"no NYSE session from START {start_day} to END {end_day}")
    return sessions


def _check_workers(workers) -> None:
    """Raise unless workers is an int from 1 to MAX_WORKERS."""
    # bool is a subclass of int, so True would otherwise pass as 1
    if isinstance(workers, bool) or not isinstance(workers, int) or not 1 <= workers <= MAX_WORKERS:
        raise ValueError(f"workers must be an int from 1 to {MAX_WORKERS}, got {workers!r}")


def _switched_on(pulls: list) -> list:
    """The entries whose on flag is True, in list order."""
    return [entry for entry in pulls if entry["on"]]


def _check_pulls(pulls: list, data_dir) -> None:
    """Check every entry, shared folders (on or off) and that one is on; match or save specs of entries that are on."""
    if not isinstance(pulls, list) or not pulls:
        raise ValueError(f"pulls must be a non-empty list of entries, got {pulls!r}")
    problems = []
    for entry in pulls:
        try:
            datasets.validate_pull(entry)
        except ValueError as error:
            problems.append(str(error))
    if problems:
        raise ValueError("\n".join(problems))
    folders = collections.Counter(
        (datasets.asset_for(entry["method"]), symbol, entry["name"]) for entry in pulls for symbol in entry["symbols"]
    )
    shared = sorted(folder for folder, count in folders.items() if count > 1)
    if shared:
        raise ValueError(f"{shared} would be written more than once; give each entry its own name and list each symbol once")
    if not _switched_on(pulls):
        raise ValueError("every pull entry is off, so there is nothing to pull; set on to True for at least one entry")
    # a pull that is off leaves its folder alone, so its settings may differ from what is stored
    for entry in _switched_on(pulls):
        for symbol in entry["symbols"]:
            asset = datasets.asset_for(entry["method"])
            storage.ensure_spec(data_dir, asset, symbol, entry["name"], datasets.spec_for(entry))


def _tasks(sessions: list[Session], pulls: list) -> list[Task]:
    """Every task in run order: by session, then entry, then symbol."""
    return [
        Task(session, entry, symbol, datasets.asset_for(entry["method"]), entry["name"])
        for session in sessions
        for entry in pulls
        for symbol in entry["symbols"]
    ]


def _skip_reason(task: Task, data_dir, latest: Session, known_empty: set, overwrite: bool, retry_empty: bool) -> str:
    """Why a task is skipped, or an empty string to pull it."""
    if not overwrite and storage.has(data_dir, task.asset, task.symbol, task.name, task.session.date):
        return "stored"
    key = (task.asset, task.symbol, task.name, task.session.date.isoformat())
    # the latest session is always tried again: the vendor may publish it late
    if not retry_empty and task.session.date != latest.date and key in known_empty:
        return "empty before"
    return ""


def _dropped_message(dropped: dict[str, int]) -> str:
    """Rows dropped per reason, e.g. 'dropped 760 beyond max_dte, 1072 settled'; empty if none."""
    parts = [f"{count} {reason}" for reason, count in dropped.items() if count]
    return "dropped " + ", ".join(parts) if parts else ""


def _fetch_and_store(task: Task, data_dir, overwrite: bool) -> dict:
    """Call, keep the contract window, stamp and write one task; returns the manifest fields it sets."""
    kwargs, asof_hhmm = datasets.build_call(task.entry, task.symbol, task.session)
    df = client.call(task.asset, task.entry["method"], kwargs)
    message = ""
    if task.asset == "options" and not df.empty:
        df, dropped = datasets.enforce_window(df, task.symbol, task.session, asof_hhmm, task.entry["args"]["max_dte"])
        message = _dropped_message(dropped)
    if df.empty:
        return {"status": "empty", "message": message}
    stamped = datasets.stamp(df, task.asset, task.symbol, task.session, asof_hhmm)
    file = storage.write(data_dir, stamped, task.asset, task.symbol, task.name, task.session.date, overwrite=overwrite)
    expiries = int(stamped["expiration"].nunique()) if "expiration" in stamped.columns else ""
    relative = file.relative_to(Path(data_dir)).as_posix()
    return {"status": "ok", "rows": len(stamped), "expiries": expiries, "file": relative, "message": message}


def _pull_one(task: Task, data_dir, mode: str, overwrite: bool) -> tuple[dict, Exception | None]:
    """Run one task; returns its manifest row and an error that must end the run."""
    row = {
        "asset": task.asset, "symbol": task.symbol, "name": task.name, "date": task.session.date.isoformat(),
        "mode": mode, "status": "error", "rows": 0, "expiries": "", "file": "",
        "pulled_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "seconds": 0.0, "message": "",
    }
    started = time.perf_counter()
    stop = None
    try:
        row.update(_fetch_and_store(task, data_dir, overwrite))
    except (datasets.SessionHoursError, client.CallError) as error:
        row["message"] = str(error)
    except Exception as error:
        # StopPull or something unexpected: record the attempt, then end the run
        row["message"] = str(error) if isinstance(error, client.StopPull) else f"{type(error).__name__}: {error}"
        stop = error
    row["seconds"] = round(time.perf_counter() - started, 2)
    return row, stop


def _label(task: Task) -> str:
    """session, asset, symbol and name, aligned for the run log."""
    return f"{task.session.date}  {task.asset:7s}  {task.symbol:5s}  {task.name:14s}"


def _print_result(task: Task, row: dict) -> None:
    """One line for a task that was attempted, ending with its manifest message: dropped counts or the error."""
    line = f"{_label(task)}  {row['status']:7s}  rows {row['rows']:>7}  expiries {row['expiries']:>3}  {row['seconds']:7.2f} s"
    if row["message"]:
        line += f"  {row['message']}"
    print(line)


def _first_line(mode: str, sessions: list[Session], latest: Session, task_count: int, off: list[str],
                workers: int) -> str:
    """What the run covers; in update mode it says first that END is ignored."""
    label = "update (END is ignored)" if mode == "update" else mode
    return (
        f"{label}: {sessions[0].date} to {sessions[-1].date}, {len(sessions)} session(s), {task_count} task(s); "
        f"latest completed session {latest.date}; pulls off: {', '.join(off) or 'none'}; workers {workers}"
    )


def _print_summary(counts: collections.Counter, sessions: list[Session], started: float) -> None:
    """The run's totals by outcome, its first and last session, and its wall time since started (perf_counter)."""
    totals = ", ".join(f"{label} {counts[label]}" for label in SUMMARY_COUNTS)
    wall_seconds = time.perf_counter() - started
    print(f"done: {totals}; sessions {sessions[0].date} to {sessions[-1].date}; wall time {wall_seconds:.1f} s")


def _to_pull(tasks: list[Task], data_dir, latest: Session, known_empty: set, overwrite: bool, retry_empty: bool,
             counts: collections.Counter):
    """The tasks to pull, in run order; a skipped task is counted when it is reached."""
    for task in tasks:
        reason = _skip_reason(task, data_dir, latest, known_empty, overwrite, retry_empty)
        if reason:
            counts[f"skipped as {reason}"] += 1
            continue
        yield task


def _record(task: Task, row: dict, data_dir, counts: collections.Counter) -> None:
    """Append a finished task's manifest row, count it and print its line."""
    storage.append_manifest(data_dir, row)
    counts[row["status"]] += 1
    _print_result(task, row)


def _submit(pool, running: dict, to_pull, count: int, data_dir, mode: str, overwrite: bool) -> None:
    """Start up to count more tasks from to_pull; running maps each future to its task."""
    for task in itertools.islice(to_pull, count):
        running[pool.submit(_pull_one, task, data_dir, mode, overwrite)] = task


def _record_running(running: dict, data_dir, counts: collections.Counter) -> None:
    """Wait for every running task and record each as it finishes."""
    for future in concurrent.futures.as_completed(list(running)):
        row, _ = future.result()
        _record(running[future], row, data_dir, counts)
        del running[future]


def _pull_in_parallel(to_pull, data_dir, mode: str, overwrite: bool, workers: int, counts: collections.Counter,
                      sessions: list[Session], started: float) -> None:
    """Keep up to workers tasks in flight and record each as it finishes; a stop or Ctrl+C waits for the running ones."""
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=workers)
    running, stop, stop_message = {}, None, ""
    try:
        # one task more is started only as one finishes, so a stop or Ctrl+C has nothing queued to cancel
        _submit(pool, running, to_pull, workers, data_dir, mode, overwrite)
        while running:
            done, _ = concurrent.futures.wait(running, return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                row, task_stop = future.result()
                # rows go in finish order: known_empty takes the last row per key, and a run attempts each key once
                _record(running[future], row, data_dir, counts)
                # dropped only once recorded, so a Ctrl+C inside _record still leaves the task to be recorded
                del running[future]
                if task_stop is not None and stop is None:
                    stop, stop_message = task_stop, row["message"]
            if stop is None:
                _submit(pool, running, to_pull, len(done), data_dir, mode, overwrite)
    except KeyboardInterrupt:
        print(f"stopping: waiting for {len(running)} running task(s); Ctrl+C again quits without recording them")
        _record_running(running, data_dir, counts)
        _print_summary(counts, sessions, started)
        raise
    finally:
        # nothing is queued; after a second Ctrl+C the running tasks are left to finish unrecorded
        pool.shutdown(wait=False)
    if stop is not None:
        _print_summary(counts, sessions, started)
        print(f"run stopped: {stop_message}")
        raise stop


def run(mode: str, start, end, pulls: list, data_dir, overwrite: bool, retry_empty: bool,
        workers: int) -> dict[str, int]:
    """Pull every entry that is on, for each symbol and session of the run, into data_dir, up to workers tasks at once;
    returns the summary counts."""
    _check_workers(workers)
    started = time.perf_counter()
    latest = trading_calendar.latest_completed()
    sessions = _sessions(mode, start, end, latest)
    _check_pulls(pulls, data_dir)
    known_empty = storage.known_empty(data_dir)
    tasks = _tasks(sessions, _switched_on(pulls))
    off = [entry["name"] for entry in pulls if not entry["on"]]
    print(_first_line(mode, sessions, latest, len(tasks), off, workers))
    counts = collections.Counter()
    if workers > 1:
        to_pull = _to_pull(tasks, data_dir, latest, known_empty, overwrite, retry_empty, counts)
        _pull_in_parallel(to_pull, data_dir, mode, overwrite, workers, counts, sessions, started)
    else:
        for task in tasks:
            reason = _skip_reason(task, data_dir, latest, known_empty, overwrite, retry_empty)
            if reason:
                counts[f"skipped as {reason}"] += 1
                continue
            row, stop = _pull_one(task, data_dir, mode, overwrite)
            storage.append_manifest(data_dir, row)
            counts[row["status"]] += 1
            _print_result(task, row)
            if stop is not None:
                _print_summary(counts, sessions, started)
                print(f"run stopped: {row['message']}")
                raise stop
    _print_summary(counts, sessions, started)
    return {label: counts[label] for label in SUMMARY_COUNTS}


def show_inventory(data_dir) -> None:
    """Print what is stored: one row per asset, symbol and name."""
    table = storage.inventory(data_dir)
    if table.empty:
        print("inventory: no files stored")
        return
    print("inventory:")
    print(table.to_string(index=False))
