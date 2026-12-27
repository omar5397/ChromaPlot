"""Machine profile, paper presets, and simple input validation.

Safety notes
------------
* The built-in defaults mirror ``config/grbl-profile.json`` (sx=sy=5,
  travel/draw/max_rate=250 mm/min, acceleration=5 mm/s^2).  A corrupt or
  missing profile must never silently turn into a wildly different machine
  scale, so every fallback is reported: ``load_profile`` attaches the list
  of warnings to the returned dict under ``'_load_warnings'`` (the desktop
  UI shows them), emits them through :mod:`warnings`, and forwards them to
  an optional ``on_warning`` callback.
* Every known key is type- and range-checked on load.  NaN/Infinity,
  strings where numbers belong, booleans where numbers belong (and vice
  versa), and out-of-range values are rejected per key and replaced with
  the safe default for that key, with a warning naming the key.
* ``save_profile`` validates before writing and writes atomically
  (temporary file in the same directory + ``os.replace``), so a crash or
  power loss mid-save cannot leave a truncated JSON behind.
"""

import json
import math
import os
import tempfile
import warnings
from pathlib import Path


DEFAULT_PROFILE = {
    'width': 297.0,
    'height': 210.0,
    'sx': 5.0,
    'sy': 5.0,
    # Logical-axis direction inversion.  On this CoreXY firmware $3 inverts
    # the A/B motors, so only "both" or "neither" can be honoured; a single
    # inverted axis is rejected loudly by the controller instead of being
    # silently ignored.
    'invert_x': False,
    'invert_y': False,
    'baud': 115200,
    'pen_up_s': 80,
    'pen_down_s': 40,
    'servo_hold_at_up': True,
    'settle_ms': 500,
    'travel_feed': 250.0,
    'draw_feed': 250.0,
    'max_rate': 250.0,
    'acceleration': 5.0,
    # Junction deviation ($11): the firmware default 0.01 mm makes the
    # planner brake hard at every small vertex of a traced curve
    # (stop-start judder with the pen down).  0.05 mm keeps corner
    # speeds ~2.2x higher; geometry is unchanged (steps are exact),
    # only the speed through vertices rises.
    'junction_deviation': 0.05,
    'park_on_swap': True,
    'park_x': 148.5,
    'park_y': 15.0,
    # Deprecated: this firmware does not implement GRBL $J jog commands, so
    # jogging always uses a checked relative G1 move.  The key is kept (and
    # validated) only so old profile files keep loading; it has no effect.
    'use_grbl_jog': False,
    # Persisted UI / paper / display settings (restored between sessions).
    'paper_preset': 'A4 Landscape (297 x 210 mm)',
    'paper_w': 297.0,
    'paper_h': 210.0,
    'margin': 15.0,
    'center_art': True,
    'off_x': 0.0,
    'off_y': 0.0,
    'show_travel': False,
    'show_frame': True,
    'plot_width': 140.0,
    'angle': 0.0,
    'skip_white': True,
    'fill_regions': True,
    'exact_mode': False,
    'exact_tolerance': 0.01,
    'exact_edge_cleanup': True,
    # Drawing mode: 'colors' (marker layers) or 'bw_edges'
    # (black & white edges, one dark pen, no swaps).
    'draw_mode': 'colors',
    'edge_sensitivity': 50.0,
    'bw_shading': True,
    # Flip the source image vertically before conversion, for machines
    # whose physical Y runs opposite to the drawing (result upside down,
    # X correct).  Off by default so existing setups are unchanged.
    'flip_y': False,
    'jog_step': 5.0,
    'jog_feed': 250.0,
}

PAPER_PRESETS = {
    'A4 (210 x 297 mm)': (210.0, 297.0),
    'A4 Landscape (297 x 210 mm)': (297.0, 210.0),
    'A3 (297 x 420 mm)': (297.0, 420.0),
    'Letter (216 x 279 mm)': (215.9, 279.4),
    'A5 (148 x 210 mm)': (148.0, 210.0),
    'Square (180 x 180 mm)': (180.0, 180.0),
    'Custom': None,
}

# Reasonable upper bounds shared by profile validation and the Settings UI.
# They are deliberately generous for a student plotter but finite, so a typo
# such as 250000 mm/min cannot reach the firmware.
MAX_FEED_MM_MIN = 10000.0
MAX_ACCELERATION_MM_S2 = 2000.0
MAX_JOG_FEED_MM_MIN = 10000.0
MAX_JOG_STEP_MM = 500.0

_ALLOWED_BAUDS = (9600, 19200, 38400, 57600, 115200, 230400, 250000, 500000, 1000000)

# key -> (kind, minimum, maximum); kind is 'float', 'int', 'bool' or 'str'.
_PROFILE_SPEC = {
    'width': ('float', 1.0, 5000.0),
    'height': ('float', 1.0, 5000.0),
    'sx': ('float', 1.0, 2000.0),
    'sy': ('float', 1.0, 2000.0),
    'invert_x': ('bool', None, None),
    'invert_y': ('bool', None, None),
    'baud': ('int', min(_ALLOWED_BAUDS), max(_ALLOWED_BAUDS)),
    'pen_up_s': ('int', 0, 180),
    'pen_down_s': ('int', 0, 180),
    'servo_hold_at_up': ('bool', None, None),
    'settle_ms': ('int', 20, 5000),
    'travel_feed': ('float', 1.0, MAX_FEED_MM_MIN),
    'draw_feed': ('float', 1.0, MAX_FEED_MM_MIN),
    'max_rate': ('float', 1.0, MAX_FEED_MM_MIN),
    'acceleration': ('float', 1.0, MAX_ACCELERATION_MM_S2),
    'junction_deviation': ('float', 0.001, 1.0),
    'park_on_swap': ('bool', None, None),
    'park_x': ('float', 0.0, 5000.0),
    'park_y': ('float', 0.0, 5000.0),
    'use_grbl_jog': ('bool', None, None),
    'paper_preset': ('str', None, None),
    'paper_w': ('float', 10.0, 5000.0),
    'paper_h': ('float', 10.0, 5000.0),
    'margin': ('float', 0.0, 1000.0),
    'center_art': ('bool', None, None),
    'off_x': ('float', -5000.0, 5000.0),
    'off_y': ('float', -5000.0, 5000.0),
    'show_travel': ('bool', None, None),
    'show_frame': ('bool', None, None),
    'plot_width': ('float', 1.0, 5000.0),
    'angle': ('float', -360.0, 360.0),
    'skip_white': ('bool', None, None),
    'fill_regions': ('bool', None, None),
    'exact_mode': ('bool', None, None),
    'exact_tolerance': ('float', 0.0, 1.0),
    'exact_edge_cleanup': ('bool', None, None),
    'draw_mode': ('str', None, None),
    'edge_sensitivity': ('float', 0.0, 100.0),
    'bw_shading': ('bool', None, None),
    'flip_y': ('bool', None, None),
    'jog_step': ('float', 0.01, MAX_JOG_STEP_MM),
    'jog_feed': ('float', 1.0, MAX_JOG_FEED_MM_MIN),
}

_LEGACY_KEYS = ('pen_mode', 'pen_up_cmd', 'pen_down_cmd', 'z_up', 'z_down', 'z_feed')


def parse_number(value, name='value'):
    """Parse finite float or raise a user-friendly ValueError."""
    if isinstance(value, bool):
        raise ValueError(f'Invalid {name}: {value!r}')
    try:
        num = float(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f'Invalid {name}: {value!r}') from exc
    if not math.isfinite(num):
        raise ValueError(f'{name} must be finite.')
    return num


def parse_positive(value, name='value'):
    """Parse strictly positive float."""
    num = parse_number(value, name)
    if num <= 0:
        raise ValueError(f'{name} must be greater than zero.')
    return num


def pen_commands(_profile=None):
    """Return the fixed servo commands used by ChromaPlot firmware."""
    return 'M5', 'M3', 0.0


def _validate_value(key, value):
    """Return (ok, cleaned_value, problem_description)."""
    kind, low, high = _PROFILE_SPEC[key]
    if kind == 'bool':
        if not isinstance(value, bool):
            return False, None, f'expected true/false, got {value!r}'
        return True, value, ''
    if kind == 'str':
        if not isinstance(value, str) or len(value) > 200 or any(
            ord(ch) < 32 for ch in value
        ):
            return False, None, f'expected a short text value, got {value!r}'
        return True, value, ''
    # Numeric kinds: reject bools (a subclass of int), strings, NaN/Infinity.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False, None, f'expected a number, got {value!r}'
    number = float(value)
    if not math.isfinite(number):
        return False, None, f'expected a finite number, got {value!r}'
    if kind == 'int':
        if number != int(number):
            return False, None, f'expected a whole number, got {value!r}'
        number = int(number)
    if low is not None and number < low:
        return False, None, f'{number:g} is below the safe minimum {low:g}'
    if high is not None and number > high:
        return False, None, f'{number:g} exceeds the safe maximum {high:g}'
    if key == 'baud' and number not in _ALLOWED_BAUDS:
        return False, None, f'baud rate {number} is not a standard serial speed'
    return True, number, ''


def validate_profile(saved):
    """Validate a raw profile mapping.

    Returns ``(profile, warnings)`` where *profile* always contains every
    known key with a safe value: valid saved values are kept, invalid or
    missing ones fall back to :data:`DEFAULT_PROFILE` and are reported in
    *warnings*.  Unknown keys are dropped (with a warning); legacy keys are
    dropped silently for backwards compatibility.
    """
    profile = dict(DEFAULT_PROFILE)
    problems = []
    if not isinstance(saved, dict):
        return profile, [f'profile is not a JSON object (got {type(saved).__name__})']
    for key, value in saved.items():
        if key in _LEGACY_KEYS or (isinstance(key, str) and key.startswith('_')):
            continue
        if key not in _PROFILE_SPEC:
            problems.append(f'unknown profile key {key!r} ignored')
            continue
        ok, cleaned, problem = _validate_value(key, value)
        if ok:
            profile[key] = cleaned
        else:
            problems.append(
                f'profile key {key!r} rejected ({problem}); '
                f'using safe default {DEFAULT_PROFILE[key]!r}'
            )

    # Cross-field checks that a per-key range cannot express.
    if abs(profile['sx'] - profile['sy']) > 1e-9:
        # CoreXY sums X/Y steps directly and the firmware keeps one
        # steps/mm value; differing values would distort geometry.
        problems.append(
            f"steps/mm differ between X ({profile['sx']:g}) and Y "
            f"({profile['sy']:g}); CoreXY requires equal values, using "
            f"safe default {DEFAULT_PROFILE['sx']:g} for both"
        )
        profile['sx'] = DEFAULT_PROFILE['sx']
        profile['sy'] = DEFAULT_PROFILE['sy']
    if profile['pen_up_s'] == profile['pen_down_s']:
        problems.append(
            'pen UP and DOWN angles are equal; using safe defaults '
            f"{DEFAULT_PROFILE['pen_up_s']}/{DEFAULT_PROFILE['pen_down_s']}"
        )
        profile['pen_up_s'] = DEFAULT_PROFILE['pen_up_s']
        profile['pen_down_s'] = DEFAULT_PROFILE['pen_down_s']
    for feed_key in ('travel_feed', 'draw_feed'):
        if profile[feed_key] > profile['max_rate']:
            problems.append(
                f'{feed_key} {profile[feed_key]:g} exceeds max_rate '
                f"{profile['max_rate']:g}; clamped to max_rate"
            )
            profile[feed_key] = profile['max_rate']
    if not (0.0 <= profile['park_x'] <= profile['width']
            and 0.0 <= profile['park_y'] <= profile['height']):
        problems.append(
            f"park position ({profile['park_x']:g}, {profile['park_y']:g}) is outside "
            f"the travel area {profile['width']:g} x {profile['height']:g}; "
            'using bottom-center instead'
        )
        profile['park_x'] = profile['width'] * 0.5
        profile['park_y'] = min(15.0, profile['height'])
    if profile['draw_mode'] not in ('colors', 'bw_edges'):
        problems.append(
            f"unknown draw_mode {profile['draw_mode']!r}; using 'colors'"
        )
        profile['draw_mode'] = 'colors'
    if profile['paper_preset'] not in PAPER_PRESETS:
        problems.append(
            f"unknown paper preset {profile['paper_preset']!r}; using 'Custom'"
        )
        profile['paper_preset'] = 'Custom'
    if profile['margin'] * 2 >= min(profile['paper_w'], profile['paper_h']):
        problems.append(
            f"margin {profile['margin']:g} leaves no drawable area on "
            f"{profile['paper_w']:g} x {profile['paper_h']:g} paper; "
            f"using default {DEFAULT_PROFILE['margin']:g}"
        )
        profile['margin'] = DEFAULT_PROFILE['margin']
    return profile, problems


def load_profile(profile_path, on_warning=None):
    """Load the saved machine profile, reporting every fallback.

    The returned dict is always complete and safe to use.  Any problem
    (missing file, corrupt JSON, invalid values) is collected into
    ``profile['_load_warnings']`` and also passed to *on_warning* (a
    callable taking one string) and to :mod:`warnings`, so the fallback to
    defaults is never silent.
    """
    path = Path(profile_path)
    problems = []
    saved = None
    try:
        if path.exists():
            # json.loads accepts NaN/Infinity literals; validate_profile
            # rejects those values per key below.
            saved = json.loads(path.read_text(encoding='utf-8'))
        else:
            problems.append(
                f'profile file not found ({path}); using built-in defaults '
                f"(steps/mm {DEFAULT_PROFILE['sx']:g}, max rate "
                f"{DEFAULT_PROFILE['max_rate']:g} mm/min). "
                'Verify the machine calibration before plotting.'
            )
    except (OSError, ValueError, TypeError) as exc:
        problems.append(
            f'profile file {path} could not be read ({exc}); using built-in '
            f"defaults (steps/mm {DEFAULT_PROFILE['sx']:g}, max rate "
            f"{DEFAULT_PROFILE['max_rate']:g} mm/min). "
            'Verify the machine calibration before plotting.'
        )

    if saved is None:
        profile = dict(DEFAULT_PROFILE)
    else:
        profile, validation_problems = validate_profile(saved)
        problems.extend(validation_problems)

    if problems:
        profile['_load_warnings'] = list(problems)
        for problem in problems:
            warnings.warn(f'ChromaPlot profile: {problem}', UserWarning, stacklevel=2)
            if on_warning is not None:
                try:
                    on_warning(problem)
                except Exception:
                    pass
    return profile


def save_profile(profile_path, profile):
    """Validate and atomically persist the machine profile to JSON.

    Raises ValueError (without touching the existing file) if any known
    value is invalid, and OSError if the write itself fails.  The write
    goes to a temporary file in the same directory, is flushed/fsynced,
    then renamed over the target with :func:`os.replace`.
    """
    if not isinstance(profile, dict):
        raise ValueError('Profile must be a mapping of settings.')
    # Validate the values we are about to persist; refuse to write junk
    # that load_profile would later have to reject.
    cleaned, problems = validate_profile(profile)
    hard_problems = [p for p in problems if 'unknown profile key' not in p]
    if hard_problems:
        raise ValueError('Refusing to save invalid profile: ' + '; '.join(hard_problems))

    path = Path(profile_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(cleaned, indent=2, allow_nan=False) + '\n'
    fd, temp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=path.name + '.', suffix='.tmp'
    )
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    except BaseException:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise
