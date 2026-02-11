from enum import Enum
from typing import Final


class IlsConfig(Enum):
    NIR: Final = 0,
    RED: Final = 1,
    GREEN: Final = 2,
    BLUE: Final = 3
