"""Shared test setup for vla_skills tests."""

import os
import sys

# Allow `import vla_skills.*` straight from the source tree, without a colcon build.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
