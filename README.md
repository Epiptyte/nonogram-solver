# Nonogram solver

Entry for make.fun's "Build the best nonogram solver, 2 December 2026"
bounty. One file, `main.ts` (plain JavaScript, Node standard library
only), reads `MAKEFUN_INPUT_DIR` and writes `MAKEFUN_OUTPUT_DIR`.

## Method

- **Exact line solving** by forward/backward dynamic programming: for
  each row and column, every placement of its clue's blocks consistent
  with the known cells is considered, and the cells all placements agree
  on are fixed. Propagated to a fixed point over rows and columns.
- **Depth-first search** when propagation stalls: branch on the first
  unknown cell of the row or column with the fewest unknown cells left,
  filled first, with propagation after every branch.
- **Deterministic work budget**: the search is cut off by a count of
  line solves (scaled to the puzzle's area), never by the wall clock, so
  two runs write identical bytes. A puzzle that cannot be solved inside
  its budget still gets a well-formed answer.

## Local results (practice set)

- Score 500,000 of 1,000,000 (5 of 10 puzzles solved), against the house
  baseline line-guess 1.0.0 at 200,000 (2 of 10). Total run about 15 s
  locally, inside the 60 s wall budget.
- The same solver scores 400,000–500,000 on three freshly drawn sets
  from the kit's generator, solving the 15–30 tier every time.
