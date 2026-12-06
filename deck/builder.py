"""
This module is where the building of vearious simualtion decks is done.
It is also designed to auto-detect the base template unit system (either metric of field units) and build the deck accordingly.
It also provide a way to chose the configurable parameters of the deck and build the deck accordingly.
A costume parameter can be added to the deck by adding it to the deck builder class and then calling the build method with the parameter name and value.
The major controls that will be used are STG/BHP/Shutin (others can be added as needed).
"""

from __future__ import annotations
import re
from pathlib import Path
from typing import Callable, Optional
from dataclasses import dataclass, field

# The unit detection system

def detect_unit_system(template_text: str) -> str:
    unit_match = re.search(r"\*INUNIT\s+(\*\w+)", template_text, re.IGNORECASE)
    if not unit_match:
        raise ValueError("INUNIT keyword not found--cannot detect unit system." \
        "Ensure the template contains a line like '*INUNIT FIELD' or '*INUNIT SI'.")
    unit_token = unit_match.group(1).strip("*").upper()
    mapping = {
        "FIELD": "field",
        "METRIC": "metric",
        "SI": "si",
        "LAB": "lab",
        }  

    if unit_token not in mapping:
        raise ValueError(f"Unknown unit system token: {unit_token}"
                         f"Expected one of: {', '.join(mapping.keys())}")
    return mapping[unit_token]

# _INUNIT_RE = re.compile(r"\*INUNIT\s+(\*\w+)", re.IGNORECASE)

# _INUNIT_MAP = {
#     "FIELD": "field",
#     "SI": "si",
#     "METRIC": "metric",
#     "LAB": "lab",
# }

# def detect_unit_system(template_text: str) -> str:
#     """Return 'field', 'si', 'metric', or 'lab' based on *INUNIT keyword.

#     Raises
#     ------
#     ValueError
#         If *INUNIT keyword is missing or has an unrecognized value.
#     """
#     match = _INUNIT_RE.search(template_text)
#     if not match:
#         raise ValueError(
#             "*INUNIT keyword not found in template — cannot determine unit system. "
#             "Ensure template contains a line like '*INUNIT *FIELD' or '*INUNIT *SI'."
#         )
#     unit_token = match.group(1).strip("*").upper()
#     if unit_token not in _INUNIT_MAP:
#         raise ValueError(
#             f"Unrecognized *INUNIT value: '{unit_token}'. "
#             f"Expected one of: {', '.join(_INUNIT_MAP.keys())}"
#         )
#     return _INUNIT_MAP[unit_token]

# a class that specifies the parameters

@dataclass
class ParamSpec:
    name: str
    pattern: str
    formatter: Callable[[float], str] = field(default=lambda v: f"{v:.6E}")
    required: bool = True
    description: str = ""

    def compile(self) -> re.Pattern:
        return re.compile(self.pattern, re.IGNORECASE | re.MULTILINE)
    
# Default specs for common CMG keywords (work for both unit systems)
DEFAULT_SPECS = [
    ParamSpec(
        name="stg_rate",
        pattern=r"(\*OPERATE\s+\**MAX\s+\**STG\s+)[0-9.Ee+\-]+",
        formatter=lambda v: f"{v:.6E}",
        description="Surface gas injection rate (STG)",
    ),
    ParamSpec(
        name="bhp",
        pattern=r"(\*OPERATE\s+\*MAX\s+\*BHP\s+)[0-9.Ee+\-]+",
        formatter=lambda v: f"{v:.3f}",
        description="Bottom-hole pressure limit (BHP)",
    ),
    ParamSpec(
        name="water_rate",
        pattern=r"(\*OPERATE\s+\*MAX\s+\*WAT\s+)[0-9.Ee+\-]+",
        formatter=lambda v: f"{v:.6E}",
        required=False,
        description="Water injection rate",
    ),
    ParamSpec(
        name="gas_rate",
        pattern=r"(\*OPERATE\s+\*MAX\s+\*GAS\s+)[0-9.Ee+\-]+",
        formatter=lambda v: f"{v:.6E}",
        required=False,
        description="Gas injection rate (alternative keyword)",
    ),
]

# Schedule/output control specs
SCHEDULE_SPECS = [
    ParamSpec(
        name="sr3_frequency",
        pattern=r"(\*WSRF\s+\*GRID\s+\*)TNEXT\b",
        formatter=lambda _: "TIME",
        required=False,
        description="Write SR3 at every timestep instead of report times",
    ),
]

# Handling Shutin schedule
SHUTIN_LINE_RE = re.compile(r"^\s*\*SHUTIN\s+1\s*$", re.IGNORECASE | re.MULTILINE)
DATE_RE = re.compile(r"^\s*DATE\s+(\d{4})\s+(\d{2})\s+(\d{2})", re.IGNORECASE | re.MULTILINE)

def set_shutin_at_year(text: str, year: int) -> str:
    """Insert *SHUTIN 1 before the first DATE line for the given year."""
    text = SHUTIN_LINE_RE.sub("", text)

    target_marker = f"DATE {year}"
    lines = text.splitlines()
    new_lines = []
    inserted = False
    for line in lines:
        if not inserted and line.strip().upper().startswith(target_marker):
            new_lines.append("*SHUTIN 1")
            inserted = True
        new_lines.append(line)

    if not inserted:
        raise ValueError(f"No DATE line found for year {year} in template")

    return "\n".join(new_lines)


def build_custom_schedule(
    text: str,
    schedule_years: list[int],
    shutin_year: Optional[int] = None,
) -> str:
    """Replace the entire schedule section with a custom one.
    """
    first_date_match = DATE_RE.search(text)
    if not first_date_match:
        raise ValueError("No DATE lines found in template — cannot build custom schedule")

    schedule_start_idx = first_date_match.start()
    prefix = text[:schedule_start_idx].rstrip()

    lines = []
    for year in sorted(set(schedule_years)):
        if shutin_year is not None and year == shutin_year:
            lines.append("*SHUTIN 1")
        lines.append("*WSRF *GRID *TNEXT")
        lines.append(f"DATE {year} 01 01")
    if shutin_year is not None and shutin_year > max(schedule_years):
        lines.append("*SHUTIN 1")

    return prefix + "\n" + "\n".join(lines) + "\n*STOP\n"


# Construct Main builder class
@dataclass
class DeckBuilder:
    """Builds modified GEM decks from a user template.

    Usage
    -----
    builder = DeckBuilder("my_template.dat")
    builder.set_params(stg_rate=5e5, bhp=35000)
    builder.enable_frequent_sr3()
    builder.set_shutin_year(2015)
    builder.write("models/run1.dat")
    """

    template_path: Path
    custom_specs: list[ParamSpec] = field(default_factory=list)

    _text: str = field(init=False, default="")
    _unit_system: str = field(init=False, default="")

    def __post_init__(self):
        self._text = self.template_path.read_text(encoding="ascii", errors="replace")
        self._unit_system = detect_unit_system(self._text)

    @property
    def unit_system(self) -> str:
        return self._unit_system

    @property
    def template_text(self) -> str:
        return self._text

    
    # Parameter Injection
    def set_params(self, **values: float) -> "DeckBuilder":
        """Set one or more parameters by internal name.

        Parameters:
        **values: param_name=value (e.g., stg_rate=5e5, bhp=35000)

        Returns:
        self (for chaining)

        Raises:
        ValueError: If a parameter is marked as required and its pattern is not found in the template.
        KeyError: If an unknown parameter name is provided.
        """
        all_specs = {s.name: s for s in DEFAULT_SPECS + self.custom_specs}

        for name, value in values.items():
            if name not in all_specs:
                raise KeyError(f"Unknown parameter '{name}'. Available: {list(all_specs.keys())}")
            spec = all_specs[name]
            regex = spec.compile()
            replacement = spec.formatter(value)
            # Use a lambda to preserve the matched prefix and replace the value
            repl = lambda match: match.group(1) + replacement
            # timeout=5 prevents ReDoS on malicious templates (Python 3.11+)
            try:
                self._text, count = regex.subn(repl, self._text, timeout=5)
            except TypeError:
                # Python < 3.11 doesn't support timeout parameter
                self._text, count = regex.subn(repl, self._text)
            # regex.subn returns a tuple: (new_string, number_of_subs_made)
            if count == 0 and spec.required:
                raise ValueError(f"Pattern for '{name}' not found in template")
        return self
    # a method that enable custom addition of specifications (what to be changed)
    def add_custom_spec(self, spec: ParamSpec) -> "DeckBuilder":
        """Register a custom parameter spec for this builder instance."""
        self.custom_specs.append(spec)
        return self

    # Schedule / output control

    def enable_frequent_sr3(self) -> "DeckBuilder":
        """Write SR3 grid output at every timestep (*WSRF *GRID *TIME)."""
        spec = next((s for s in SCHEDULE_SPECS if s.name == "sr3_frequency"), None)
        if spec is None:
            raise ValueError("Schedule spec 'sr3_frequency' not found in SCHEDULE_SPECS")
        regex = spec.compile()
        # timeout=5 prevents ReDoS on malicious templates (Python 3.11+)
        try:
            self._text, count = regex.subn(
                lambda m: m.group(1) + spec.formatter(None), self._text, timeout=5
            )
        except TypeError:
            # Python < 3.11 doesn't support timeout parameter
            self._text, count = regex.subn(
                lambda m: m.group(1) + spec.formatter(None), self._text
            )
        if count == 0:
            pass  # Fallback could be added here
        return self

    # a method that sets the shut-in year
    def set_shutin_year(self, year: int) -> "DeckBuilder":
        """Stop injection at start of given year."""
        self._text = set_shutin_at_year(self._text, year)
        return self

    # a method for the scheduling
    def set_schedule(
        self,
        years: list[int],
        shutin_year: Optional[int] = None,
    ) -> "DeckBuilder":
        """Replace entire schedule with custom snapshot years."""
        self._text = build_custom_schedule(self._text, years, shutin_year)
        return self

    # access to raw text
    def modify(self, func: Callable[[str], str]) -> "DeckBuilder":
        """Apply arbitrary text transformation function."""
        self._text = func(self._text)
        return self

    # output
    def write(self, out_path: Path, project_root: Path | None = None) -> Path:
        """Write modified deck to file.

        If project_root is given, refuse to write outside it (path-traversal guard).
        """
        out_path = Path(out_path).resolve()
        if project_root is not None:
            project_root = Path(project_root).resolve()
            if not out_path.is_relative_to(project_root):
                raise ValueError(f"Output path escapes project directory: {out_path}")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(self._text, encoding="ascii")
        return out_path

    def get_text(self) -> str:
        return self._text

# Convinience function
def make_deck(
    template: Path | str,
    out_path: Path | str,
    params: dict[str, float],
    *,
    shutin_year: Optional[int] = None,
    frequent_sr3: bool = True,
    schedule_years: Optional[list[int]] = None,
    custom_specs: Optional[list[ParamSpec]] = None,
    project_root: Optional[Path] = None,
) -> Path:
    """One-shot deck generation from template to output file.

    Parameters
    ----------
    template: Path to user .dat template
    out_path: Output .dat path
    params: Dict of parameter_name → value (e.g., {'stg_rate': 5e5, 'bhp': 35000})
    shutin_year: Year to insert *SHUTIN 1 (optional)
    frequent_sr3: If True, enable *WSRF *GRID *TIME
    schedule_years: If provided, replace entire schedule with these years
    custom_specs: Additional ParamSpec objects for non-standard keywords
    project_root: If given, output must stay inside this directory (safety)

    Returns
    -------
    Path to written deck
    """
    builder = DeckBuilder(Path(template), custom_specs=custom_specs or [])
    builder.set_params(**params)
    if frequent_sr3:
        builder.enable_frequent_sr3()
    if shutin_year is not None:
        builder.set_shutin_year(shutin_year)
    if schedule_years is not None:
        builder.set_schedule(schedule_years, shutin_year)
    return builder.write(Path(out_path), project_root=project_root)