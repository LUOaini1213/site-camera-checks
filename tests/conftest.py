"""tools/mutation_check.py runs these tests against a damaged copy of the package: SITECAM_SRC names the
folder that holds the copy. Without it the package in the repository is tested."""
import os
import sys

if os.environ.get("SITECAM_SRC"):
    sys.path.insert(0, os.environ["SITECAM_SRC"])
