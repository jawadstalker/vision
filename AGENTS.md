# Instructions for coding agents

Read `README.md` first (sections 0-3 and 10). Short version:

- Setup/verify: `pip install -r requirements.txt` then `python -m pytest -q` (all tests must pass before and after a change).
- Every command is `python -m src.cli.<name>`; the user is on Windows/PowerShell and communicates in Persian.
- Ship changes as a zip patch (paths relative to the project root, no wrapping folder, only that zip) unless you can commit directly;
  add tests for every change; verify the patch on a clean copy.
- Do not tune on a single scene or on the Test set; do not present oracle-box results as acceptance results; say what was not run.
- Do not commit data, weights, tokens or `configs/calibration.yaml`. TruckDrive is non-commercial.
- Next tasks: `README.md` section 10 (T1-T10). Update section 8 (results) and the test count when you change them.
