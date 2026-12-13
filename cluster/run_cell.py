# The runs for one model size on the Yale cluster. The setup cell (cluster/setup_cell.py) must have run in this notebook
# session. Use one copy of this cell per size: SIZE = "S" first, then "B", then "L". Cells started while another is
# running wait their turn, so the three can be queued. A run that already finished is skipped, so a cell can be run
# again after a session ends and it continues where it stopped. Each size gets its own result files.
import os, subprocess
assert "run" in globals() and "REPO" in globals(), "Run the setup cell first in this session."

SIZE = "S"                               # "S", "B" or "L"
SET = ""                                 # the plates and cutouts left out after screening, e.g. "--drop-bg 3 11 --drop-fg 5"
REDO = False                             # True runs everything again, also what already finished

subprocess.run(["git", "-C", REPO, "pull", "--ff-only"])        # newest code; the runs go on with what is there if this fails
exec(open(os.path.join(REPO, "cluster", "run_size.py")).read())
