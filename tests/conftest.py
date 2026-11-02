import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'tools'),str(ROOT)]

# Numerical acceptance is an explicit separate command; host tests never import frameworks.
collect_ignore = ['test_ecosystem_swift.py'] if os.environ.get('JITTOR_TRAINING_PROTOCOL') != '1' else []
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools/training'))
