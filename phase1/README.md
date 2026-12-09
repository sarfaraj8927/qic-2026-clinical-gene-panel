# Phase I submission package

QIC-2026 Phase I is a **concept** submission (15 Nov 2026 – 3 Jan 2027), not the
technical implementation. The technical implementation, benchmarks and report
belong to Phase II (4 Feb – 12 Mar 2027).

## Files

| File | Purpose |
|---|---|
| `qic2026_phase1_proposal.md` | Source proposal, three parts in the official order |
| `qic2026_phase1_proposal.docx` | Editable Word document generated from the Markdown |
| `qic2026_phase1_proposal.html` | Print-ready version; open in a browser and “Print → Save as PDF” (A4) |
| `render_proposal.py` | Regenerates the HTML from the Markdown |
| `render_proposal_docx.py` | Regenerates the DOCX from the Markdown (standard library only) |

## Official structure and length

1. **Team Introduction** — 0.5 page
2. **Proposed Quantum + AI Solution** — 2 pages
3. **Novelty, Scalability & Expected Impact** — 0.5 page

The proposal follows that order exactly. It is written as a concept document:
the working prototype is presented as feasibility evidence, while implementation
details and full benchmarks are reserved for Phase II.

## Rubric mapping

| Criterion | Weight | Where it is addressed |
|---|---:|---|
| Scientific & Technical Merit | 25% | §2 exact objective + benchmark reproduction; §3 exact general QUBO; §7 evidence table |
| Quantum + AI Relevance | 20% | §4 learned ranker; §5 hybrid pipeline; §6 resource estimates; §7 QAOA and AI results |
| Innovation & Originality | 20% | §4 learned, certificate-backed reduction; §3 exact multi-coverer encoding; Novelty paragraph |
| Feasibility | 15% | Working prototype, 57 tests, independent validator, measured runtimes |
| Scalability | 10% | §6 resource estimates; §7 200/500/1000-target scaling; Scalability paragraph |
| Impact & Challenge Relevance | 10% | Clinical coverage/risk trade-off; Sidra design loop; Impact paragraph |

## Before submitting

1. Replace the team placeholders (`[Team name]`, `[Name]`, `[institution]`) in
   the Markdown.
2. Re-render both formats:
   `python3 phase1/render_proposal.py && python3 phase1/render_proposal_docx.py`.
3. Edit the DOCX if needed, or print the HTML to PDF (A4, 3 pages target).
4. Check the official Aqora Submission tab for any extra fields or file-size
   limits.
5. Submit well before **3 January 2027**.

## What not to submit

Do not submit the repository or the notebook as the Phase I entry. They are
Phase II deliverables. Do not claim quantum advantage on 72 variables; the
proposal explicitly frames the small instance as a verification benchmark and
the general multi-coverer regime as the target for the quantum + AI path.
