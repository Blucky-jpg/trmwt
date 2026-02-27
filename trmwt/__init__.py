"""
TRMWT: Tree-structured Reasoning Model with Waddington landscape.

A neural architecture for constraint satisfaction problems like Sudoku.

Example:
    >>> from trmwt import TRMWT, TRMWTConfig
    >>> config = TRMWTConfig()
    >>> model = TRMWT(config)
"""

from trmwt.model import TRMWT
from trmwt.config import TRMWTConfig

__all__ = ["TRMWT", "TRMWTConfig"]
__version__ = "0.1.0"
