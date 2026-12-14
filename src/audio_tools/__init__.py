"""Audio Tools package."""


class AudioToolsError(Exception):
    """Domain or runtime error mapped to CLI exit code 1."""


class AudioToolsUsageError(Exception):
    """Usage or argument validation error mapped to CLI exit code 2."""
