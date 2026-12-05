"""
validate.py --- reports structural problems in a timeline as issues, not errors

The checks run in the compiled core; this module names their function.

Contains:
    validate_timeline(): checks tempos, ramps, holds, markers, cues, measures and audio
"""

from e8s._core.time import validate_timeline as validate_timeline
