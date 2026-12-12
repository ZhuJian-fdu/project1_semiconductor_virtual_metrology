"""Allow direct execution from the project root or via an absolute script path."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
