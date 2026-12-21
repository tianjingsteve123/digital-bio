# scrub_check: how the licence scrubs were checked for unchanged logic

cuPotential is pre-release software. Section 2.12 of its licence says that its performance,
benchmark, accuracy or functionality data must not be distributed or disclosed to third parties
without NVIDIA's prior written permission (see the licence note in the project README). Twice,
text that told such data was taken out of the files of this project that git tracks: in a first
scrub the numbers in comments, docstrings and help texts, in a second scrub results stated in
words. Both times the code had to stay exactly as it was.

| File | What it is |
|---|---|
| `ast_logic_equiv.py` | The checker. It blanks the text of every string literal in two versions of a Python file and compares the rest of the syntax tree: names, numbers, control flow, calls, and the number and position of the string literals must be identical. Comments are not part of the syntax tree. |

## What was checked

After each scrub the checker compared every module with a snapshot taken immediately before that
scrub, and it reported "logic identical" for each of them: `check_env.py`, `cupo_alchemy.py`,
`cupo_common.py`, `cupo_sim.py`, `cupo_targets.py`, `demo1_simple_md.py`, `demo2_md_on_off.py`
and `demo3_fep_on_off.py`, and after the second scrub also `plot_on_off.py`, `report_results.py`
and the page's `viz/on_off_dashboard/scripts/collect_results.py`.

## Where the evidence is

The snapshots hold the removed text. The checker's outputs and the checksums of the snapshots
describe that text (which file changed, in how many places, what a file hashed to before a
scrub), so they are kept with the snapshots and not in git: in the folder `notes_measured/`,
which is git-ignored and stays on the machine the measurements were made on. A reader of the
repository has the checker and this description, not the means to repeat the check.

## Repeating the check where the snapshots exist

```bash
python scripts/scrub_check/ast_logic_equiv.py <unpacked snapshot folder> . \
    check_env.py cupo_alchemy.py cupo_common.py cupo_sim.py cupo_targets.py \
    demo1_simple_md.py demo2_md_on_off.py demo3_fep_on_off.py \
    plot_on_off.py report_results.py viz/on_off_dashboard/scripts/collect_results.py
```

Exit status 0 and "logic identical" for every file means that only string texts and comments
differ.

## Fingerprints

Every result file records a fingerprint of the source files that produced it: the first 16 hex
digits of the SHA-256 of each file. A scrub changes comments and texts, so it changes these
fingerprints although the logic stays identical: a result file measured before a scrub names
other fingerprints than the files in git have. Results you measure yourself with the files of
this repository carry the fingerprints of these files for as long as you leave them unchanged.

## Scope

- Test files are outside the claim. Fixtures that had been taken from real runs were replaced by
  invented numbers; that is a change of data, not of text, and the test suite passes with them.
- The page's sample generator (`viz/on_off_dashboard/scripts/make_sample.py`) and the page's own
  test were changed on purpose (the synthetic sample was regenerated from invented numbers), so
  they are outside the claim as well.
- `git clean -fdX` deletes every git-ignored folder, `notes_measured/` and `results/` included.
  Keep a copy of both outside the repository before using it.
