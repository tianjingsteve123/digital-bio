# scrub_check: proof that the licence scrubs changed no logic

cuPotential is pre-release software. Section 2.12 of its licence says that its performance,
benchmark, accuracy or functionality data must not be distributed or disclosed to third parties
without NVIDIA's prior written permission (see the licence note in the project README). Twice,
text that told such data was taken out of the files of this project that git tracks:

| When | What was taken out | Evidence in this folder |
|---|---|---|
| 2026-11-26, before the final measurement | measured values (numbers) in comments, docstrings and help texts | `ast_check_20261127.txt`, `pre_scrub_snapshot.sha256` |
| 2026-11-27, after the final measurement | results and observed behaviour stated in words | `ast_check_words_20261127.txt`, `words_scrub_snapshot.sha256`, `fingerprints_20261127.txt` |

Both times the code had to stay exactly as it was. This folder holds the evidence for that and
the checker that produced it.

| File | What it is |
|---|---|
| `ast_logic_equiv.py` | The checker. It blanks the text of every string literal in two versions of a Python file and compares the rest of the syntax tree: names, numbers, control flow, calls, and the number and position of the string literals must be identical. Comments are not part of the syntax tree. |
| `pre_scrub_snapshot.sha256` | SHA-256 of the 32 files of the snapshot taken immediately before the first scrub (paths relative to `scrub_base_2011/`). |
| `ast_check_20261127.txt` | The checker's output for the eight measurement modules after the first scrub. |
| `words_scrub_snapshot.sha256` | SHA-256 of the files of the snapshot taken immediately before the second scrub (paths relative to `scrub2_base/`). |
| `ast_check_words_20261127.txt` | The checker's output after the second scrub: the eight measurement modules, `plot_on_off.py`, `report_results.py` and the page's `collect_results.py`. |
| `fingerprints_20261127.txt` | The first 16 hex digits of the SHA-256 of the eight measurement modules before and after the second scrub. |

## Who can repeat the check

Only the holder of the snapshots. They contain the removed text, so they are not in git:
`notes_measured/verify/pre_scrub_snapshot_20261126_2041.tar.gz` and
`notes_measured/verify/words_scrub_snapshot_20261127_1708.tar.gz` (the folder `notes_measured/` is
git-ignored and stays on the machine the measurements were made on). A reader of the repository
has the committed evidence listed above, not the means to produce it again.

Where `notes_measured/` exists:

```bash
# first scrub
mkdir -p /tmp/scrub && tar -xzf notes_measured/verify/pre_scrub_snapshot_20261126_2041.tar.gz -C /tmp/scrub
(cd /tmp/scrub/scrub_base_2011 && sha256sum -c "$OLDPWD/scripts/scrub_check/pre_scrub_snapshot.sha256")
python scripts/scrub_check/ast_logic_equiv.py /tmp/scrub/scrub_base_2011 . \
    check_env.py cupo_alchemy.py cupo_common.py cupo_sim.py cupo_targets.py \
    demo1_simple_md.py demo2_md_on_off.py demo3_fep_on_off.py

# second scrub
mkdir -p /tmp/scrub2 && tar -xzf notes_measured/verify/words_scrub_snapshot_20261127_1708.tar.gz -C /tmp/scrub2
(cd /tmp/scrub2/scrub2_base && sha256sum -c "$OLDPWD/scripts/scrub_check/words_scrub_snapshot.sha256")
python scripts/scrub_check/ast_logic_equiv.py /tmp/scrub2/scrub2_base . \
    check_env.py cupo_alchemy.py cupo_common.py cupo_sim.py cupo_targets.py \
    demo1_simple_md.py demo2_md_on_off.py demo3_fep_on_off.py \
    plot_on_off.py report_results.py viz/on_off_dashboard/scripts/collect_results.py
```

Exit status 0 and "logic identical" for every file means that only string texts and comments
differ. The first command now compares the first snapshot with files that went through both
scrubs, so it reports more changed string literals than `ast_check_20261127.txt` does; the verdict
is the same.

## Fingerprints after the second scrub

Every result file records a fingerprint of the source files that produced it: the first 16 hex
digits of the SHA-256 of each file. The second scrub came after the final measurement on the
development machine. Result files measured before it therefore name the fingerprints in the column
"before" of `fingerprints_20261127.txt`, while the files in git have the ones in the column
"after". The two versions are identical in logic (the check above); they differ in comments and
texts only. Results you measure yourself with the files of this repository carry the "after"
fingerprints for as long as you leave those files unchanged.

## Scope

- The claim of the first check covers the eight measurement modules. `plot_on_off.py` passed the
  same check right after the first scrub and was then rewritten on purpose (new figures); the
  second check covers it from that rewritten state on.
- Test files are outside the claim. In the first scrub five test files had real measurements as
  fixtures; those were replaced by invented numbers. In the second scrub the invented numbers of
  one more fixture were replaced by other invented numbers. Both are changes of data, not of text,
  and the test suite passes with them.
- The page's sample generator (`viz/on_off_dashboard/scripts/make_sample.py`) and the page's own
  test were changed on purpose in the second scrub (the invented numbers of the synthetic sample
  were replaced by other invented numbers), so they are outside the claim as well.
- `git clean -fdX` deletes every git-ignored folder, `notes_measured/` and `results/` included.
  Keep a copy of both outside the repository before using it.
