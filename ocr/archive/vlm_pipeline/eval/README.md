# Eval set — tune against the set, not one page

You tune the prompt and validator against **4–6 notices with different layouts**,
or you overfit to one document (BOWA) and ship something that breaks on the next.
Faithfulness needs a *number*, not a vibe — each case carries a hand-made gold so
we can score character-level accuracy, not just eyeball the diff.

## Layout: one folder per case

```
eval/
  cases/
    <case_id>/
      source.pdf            # the scanned notice
      gold.md               # hand-transcribed expected markdown (the CONTRACT shape)
      gold.json             # hand-filled expected field sidecar (reference_no, date, entries[])
      notes.md             # what makes this case hard (why it's in the set)
```

`cases/` is git-ignored for the PDFs if they're sensitive — keep `gold.*` and
`notes.md` checked in regardless; they're the spec.

## Required layout diversity (fill all of these)

| # | Case should exercise                              | Why it's here                              |
|---|---------------------------------------------------|--------------------------------------------|
| 1 | **single signature**, short table                 | baseline happy path                        |
| 2 | **two signatures** side by side                   | placeholder discrimination, not 1-per-page |
| 3 | **long table** (many rows) + long numbered list   | dropped/garbled-row detection              |
| 4 | **faint stamp / seal** over text                  | `[stamp]` vs. transcribing-the-seal        |
| 5 | dense **bilingual** lines (Hindi+English inline)   | the 7B-Devanagari weak spot                |
| 6 | **multi-page** notice                             | per-page processing + in-order concat      |

A deliberate adversarial case to include in scoring: a signature that *looks*
like it could be read as text — the model must emit `[signature]`, not a guess.
That is the literal "no invented signatures" failure.

## Candidate starting samples (already in ../../samples)

- `CCF_000095.pdf`, `scanned_receipt.pdf`, `output.pdf` — scanned-looking;
  triage which fit which slot above, then add the missing layouts.

## Scoring (Phase 4 will automate)

Per case, report **separately**:
- Hindi character-level accuracy vs `gold.md`
- Latin/digit character-level accuracy vs `gold.md`
- structural pass/fail: table dimensions match, ordered-list count matches,
  placeholder count + kind match
- field check: `gold.json` ids well-formed, count matches, every id/number is a
  substring of the produced markdown

Latin and Hindi are scored separately on purpose — a single blended number hides
exactly the Devanagari regression we most need to see.
