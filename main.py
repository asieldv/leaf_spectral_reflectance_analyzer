from pathlib import Path
import sys

root = Path(__file__).resolve().parent
src_dir = root / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from spectral_reflectance_analyzer.adapters.inbound.cli.main import main


if __name__ == "__main__":
    main()
