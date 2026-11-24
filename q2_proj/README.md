# Quarter 2 proposal (DSC 180A, Group B)

Everything needed for the Q2 proposal assignment (https://dsc-capstone.org/2026-27/assignments/projects/q2-proposal/). It is due **Friday, Dec 4** on Gradescope and is worth 15% of DSC 180A, in three parts worth 5% each.

| Part | Graded by | Submit | File here |
| --- | --- | --- | --- |
| 1. Written proposal | Mentor | Group PDF on Gradescope (Overleaf LaTeX template) | `proposal/proposal.pdf` (source `proposal/proposal.tex`) |
| 2. Schedule (people × weeks) | Mentor | Group PDF on Gradescope, separate from the proposal | `schedule/schedule.pdf` (source `schedule/schedule.tex`) |
| 3. Elevator pitch | TA | Each member submits their own YouTube link; dry run at the Week 8/9 TA check-in | `pitch/elevator_pitch.md` (talking points) |

`slides/Q2_Seven_Week_Plan.pptx` is a one-slide summary of the plan, built by `slides/make_plan_slide.py`. It is not required.

## The plan
- **Weeks 1–2:** each person trains one surrogate on the 1M-run TGLF campaign (`database/`): Ketan the conditional VAE ensemble, Jaden the MLP, Jay TGLF-NN (Meneghini et al. 2017). The group builds TGLF-WINN (Cao et al. 2026) together.
- **Weeks 3–4:** each person fine-tunes their own model on the 43 SAT3 CGYRO cases, all on the same leave-cases-out folds. At the end of Week 4 the group compares all four against TGLF-SAT2 and SAT3 and picks the final model.
- **Week 5:** final review with the mentors; freeze the results.
- **Weeks 6–7:** poster and final report.

## Build
```bash
cd proposal && latexmk -xelatex proposal.tex     # official template style/; needs the Fira Code font (Overleaf has it)
cd ../schedule && pdflatex schedule.tex
python3 ../slides/make_plan_slide.py ../slides/Q2_Seven_Week_Plan.pptx
```

## Before submitting
- [ ] Overleaf: `proposal.tex` uses the official course template (`DSC_Capstone_LaTeX_Template.zip`): its style files unchanged, author block with the mentors last, no abstract and no links, as the template says for the Q2 proposal. Upload `proposal/proposal_overleaf.zip` to Overleaf (New Project → Upload Project; main file `report.tex`) and compile there with XeLaTeX. The local `proposal.pdf` was built with Fira Mono in place of Fira Code, the template's code font, which isn't installed on this Mac.
- [ ] All three members and the mentors agree on the per-person split in the schedule.
- [ ] Fill in the 1M campaign's current progress in the proposal's Feasibility section, since the assignment asks you to show the data is in hand.
- [ ] Sign up for the Week 8/9 TA check-in and do the pitch dry run there.
- [ ] Each member records their own pitch and submits the YouTube link.
