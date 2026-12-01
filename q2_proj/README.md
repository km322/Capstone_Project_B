# Quarter 2 proposal (DSC 180A, Group B)

Everything needed for the Q2 proposal assignment (https://dsc-capstone.org/2026-27/assignments/projects/q2-proposal/). It is due **Friday, Dec 4** on Gradescope and is worth 15% of DSC 180A, in three parts worth 5% each.

| Part | Graded by | Submit | File here |
| --- | --- | --- | --- |
| 1. Written proposal | Mentor | Group PDF on Gradescope (Overleaf LaTeX template) | `proposal/proposal.pdf` (source `proposal/proposal.tex`) |
| 2. Schedule (people × weeks) | Mentor | Group PDF on Gradescope, separate from the proposal | `schedule/schedule.pdf` (source `schedule/schedule.tex`) |
| 3. Elevator pitch | TA | Each member submits their own YouTube link; dry run at the Week 8/9 TA check-in | `pitch/elevator_pitch.md` (talking points) |

`slides/Q2_Seven_Week_Plan.pptx` is a one-slide summary of the plan, built by `slides/make_plan_slide.py`. It is not required.

## The plan
- **Main goal (Weeks 1–7):** a general TGLF surrogate as accurate as TGLF, trained on the 1M-run TGLF campaign (`database/`).
  - **Phase 1, TGLF surrogate (Weeks 1–2):** Ketan the conditional VAE ensemble, Jaden the MLP, Jay TGLF-NN (Meneghini et al. 2017); TGLF-WINN (Cao et al. 2026) together.
  - **Phase 2, CGYRO correction (Weeks 3–4):** a small correction per model from about 200 CGYRO cases; benchmark against TGLF-SAT2 and SAT3; pick the final model at the end of Week 4.
  - **Weeks 5–7:** improve and freeze the final model; repository with a command-line tool (`predict`, `train`, `correct`, `evaluate`); report and poster.
- **Weeks 8–9 (optional):** stretch goal, better accuracy than TGLF, with one extra picked at the Week 7 checkpoint.
- **Week 10:** final report, poster and code due Mar 8; showcase Mar 13. **Week 11+ (Spring quarter):** paper with the mentors.

## Build
```bash
npx -p @mermaid-js/mermaid-cli mmdc -i proposal/figure/plan.mmd -o proposal/figure/plan.pdf --pdfFit -b white   # plan diagram
npx -p @mermaid-js/mermaid-cli mmdc -i proposal/figure/model.mmd -o proposal/figure/model.pdf --pdfFit -b white   # architecture diagram
cd proposal && latexmk -xelatex proposal.tex     # official template style/; needs the Fira Code font (Overleaf has it)
cd ../schedule && pdflatex schedule.tex
python3 ../slides/make_plan_slide.py ../slides/Q2_Seven_Week_Plan.pptx
```

## Before submitting
- [ ] Overleaf: `proposal.tex` uses the official course template (`DSC_Capstone_LaTeX_Template.zip`): its style files unchanged, author block with the mentors last, no abstract and no links, as the template says for the Q2 proposal. Zip `proposal.tex` (renamed `report.tex`), `reference.bib`, `style/` and `figure/`, upload it to Overleaf (New Project → Upload Project) and compile there with XeLaTeX. The local `proposal.pdf` was built with Fira Mono in place of Fira Code, the template's code font, which isn't installed on this Mac.
- [ ] All three members and the mentors agree on the per-person split in the schedule.
- [ ] Fill in the 1M campaign's current progress in the proposal's Feasibility section, since the assignment asks you to show the data is in hand.
- [ ] Sign up for the Week 8/9 TA check-in and do the pitch dry run there.
- [ ] Each member records their own pitch and submits the YouTube link.
