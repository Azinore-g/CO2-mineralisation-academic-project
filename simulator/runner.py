"""
This module serve as the major bridge between CMG and python.
It runs the CMG GEM headless via the executable path defined in config/paths.py and returns the output to python.
"""

from __future__ import annotations
import subprocess
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
import stat as statmod

from config import CMG_GEM_EXE, RUNS_DIR

# CMG error marker
ERROR_MARKERS = (
    "***** error",
    "* error",
    "error in",
    "fatal error",
    "stop due to",
    "abnormal termination", 
    "unrecoverable"
)

# CMG successful run markers
SUCCESS_MARKERS = (
    "normal termination",
    "end of simulation",
    "simualtion completed",
    "problem was completed",
    "elapsed cpu time",
    "clock time"
)

# CMG output files suffixes
OUTPUT_SUFFIXES = (".out", ".sr3", ".rst", ".log", ".irf", ".prt", ".restart")

# A class that detects the outcome of the simulation
@dataclass
class RunResult:

    deck: Path
    workdir: Path
    command: list[str]
    exit_code: int
    wall_seconds: float
    stdout: str
    stderr: str
    out_file: Path | None
    sr3_file: Path | None
    products: dict[str, Path] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    success_markers: list[str] = field(default_factory=list)
    tail: str = ""

    # define a property to check if the run was successful
    @property
    def ok(self) -> bool:
        """Check if the run was successful."""
        return self.exit_code == 0 and self.out_file is not None and not self.errors

    # a method that gives a summary of the run result
    def summary(self) -> str:
        """Return a summary of the run result."""
        lines = [
            f"deck          : {self.deck.name}",
            f"workdir       : {self.workdir}",
            f"exit_code     : {self.exit_code}",
            f"wall seconds  : {self.wall_seconds:.2f} s",
            f"Out_file      : {self.out_file.name if self.out_file else 'Missing'}",
            f"SR3_file      : {self.sr3_file.name if self.sr3_file else 'Missing'}",
            f"status        : {'OK' if self.ok else 'FAILED'}"
        ]
        if self.errors:
            lines.append("errors        : " + ";".join(self.errors[:5]))

        return "\n".join(lines)

# a method the decodes bytes to string and also replacing undecodable bytes with a placeholder
def decode_bytes(raw: bytes) -> str:
    return raw.decode("utf-8", errors="replace") if raw else ""

# a method that scans the text for error markers and returns a list of errors found
def scan_text(text: str) -> tuple[list[str], list[str]]:
    lower_text = text.lower()
    errors = sorted({marker for marker in ERROR_MARKERS if marker in lower_text})
    found_ok = sorted({marker for marker in SUCCESS_MARKERS if marker in lower_text})
    return errors, found_ok

# a method thhat runs the CMG GEM executable with the given deck and returns a RunResult object
def run_gem(
        deck: Path | str,
        workdir: Path | str | None = None,
        out_name: str | None = None,
        timeout: float = 3600,
        cleanup: bool = True,
) -> RunResult:
    """Run the CMG GEM executable with the given deck and return a RunResult object."""
    deck = Path(deck).resolve()
    if not deck.exists():
        raise FileNotFoundError(f"Deck file {deck} does not exist.") 
    if not CMG_GEM_EXE.exists():
        raise FileNotFoundError(f"CMG GEM executable {CMG_GEM_EXE} does not exist.")

    workdir = Path(workdir) if workdir else deck.parent / f"{deck.stem}_run"
    workdir.mkdir(parents=True, exist_ok=True)

    local_deck = workdir / deck.name
    if local_deck.exists():
        local_deck.chmod(statmod.S_IWRITE | statmod.S_IREAD)  # make it writable/readable
        local_deck.unlink()   
    shutil.copy2(deck, local_deck)
    # deck.unlink()  # delete the original deck to avoid confusion

    # provide a default output name if not specified
    if out_name is None:
        out_name = local_deck.stem

    # cleanup any previous output files
    if cleanup:
        for suffix in OUTPUT_SUFFIXES:
            stale_file = workdir / f"{local_deck.stem}{suffix}"
            if stale_file.exists():
                try:
                    stale_file.unlink()
                except OSError:
                    pass  # ignore if the file cannot be deleted

    # the command to run the CMG GEM executable
    command = [str(CMG_GEM_EXE), "-f", str(local_deck.name), "-o", out_name]
    start_time = time.perf_counter()
    try:
        process = subprocess.run(
            command,
            cwd=str(workdir),
            capture_output=True,
            timeout=timeout,
        )
        exit_code = process.returncode
        stdout = decode_bytes(process.stdout)
        stderr = decode_bytes(process.stderr)
    except subprocess.TimeoutExpired as exc:
        exit_code = -1
        stdout = decode_bytes(exc.stdout or b"")
        stderr = decode_bytes(exc.stderr or b"") + f"\n[Timeout after {timeout}s]"
    wall_seconds = time.perf_counter() - start_time

    # get the products and output files
    products: dict[str, Path] = {}
    for suffix in OUTPUT_SUFFIXES:
        product_file = workdir / f"{local_deck.stem}{suffix}"
        if product_file.exists():
            products[suffix] = product_file

    out_file = products.get(".out")
    sr3_file = products.get(".sr3")

    # scan the output for errors and success markers
    errors: list[str] = []
    found_ok: list[str] = []
    tail = ""
    if out_file and out_file.exists():
        text = out_file.read_text(encoding="utf-8", errors="replace")
        errors, found_ok = scan_text(text)
        tail = "\n".join(text.splitlines()[-20:])  # last 20 lines of the output

    if exit_code not in (0, None) and not errors:
        errors.append(f"Non-zero exit code: {exit_code}")

    return RunResult(
        deck=deck,
        workdir=workdir,
        command=command,
        exit_code=exit_code,
        wall_seconds=wall_seconds,
        stdout=stdout,
        stderr=stderr,
        out_file=out_file,
        sr3_file=sr3_file,
        products=products,
        errors=errors,
        success_markers=found_ok,
        tail=tail
    )

