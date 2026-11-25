# Q2 proposal: status and to-do

Last updated 2026-11-23 (hypothesis and feasibility revised after a self-grade against the course rubric). **Due Friday, Dec 4, on Gradescope.** It is worth 15% of DSC 180A, in three parts of 5% each.
Assignment: https://dsc-capstone.org/2026-27/assignments/projects/q2-proposal/

## Where things stand

| Part | Graded by | Status | Files |
| --- | --- | --- | --- |
| 1. Written proposal (group PDF, Overleaf template) | Mentor | Drafted, compiles; not yet on Overleaf | `proposal/proposal.tex`, `proposal/proposal.pdf`, `proposal/proposal_overleaf.zip` |
| 2. Schedule (group PDF, people × weeks) | Mentor | Drafted, compiles | `schedule/schedule.tex`, `schedule/schedule.pdf` |
| 3. Elevator pitch (each member's own YouTube link) | TA | Talking points written; nothing recorded | `pitch/elevator_pitch.md` |
| Extra: one-slide plan | Not graded | `.pptx` made; no `.key` yet | `slides/Q2_Seven_Week_Plan.pptx` (copy in `presentation/Group_B_Q2_Seven_Week_Plan.pptx`) |

## To do

### Before submitting
- [x] **Feasibility:** the proposal now says about 200,000 runs are done and all 1M are projected to finish before Q2 starts. Update the count just before submitting (`python database/run_tglf1m.py --status`). If you can, add a quick sanity check or plot of the first 200k runs, since the assignment recommends doing early analysis.
- [ ] **Agree on the split of work** with Ketan and Jay, and check it with the mentors (the proposal is treated as a contract). It appears in the proposal's Division of work section and in the schedule.
- [ ] **Confirm what "collectively work on the final model" means.** I read it as "the whole group builds TGLF-WINN together" and wrote everything that way. If it means something else, change the proposal's Approach section, the schedule's "Whole group" column, the slide and the doc.
- [ ] **Compute line:** it now says the course's GPUs will be used for training. Name the actual resource (for example DSMLP) once you know it.
- [ ] **Check the hypothesis thresholds with the mentors:** R² ≥ 0.99 against TGLF, MARE against CGYRO within 5 percentage points of TGLF-SAT2's, and at least 10⁴× faster. Claude picked the 5-point margin; adjust it if the mentors prefer a different one.
- [ ] **Upload to Overleaf:** New Project → Upload Project → `proposal/proposal_overleaf.zip` (main file `report.tex`), compile with XeLaTeX, and download the PDF from there. The local PDF uses Fira Mono because Fira Code isn't installed on this Mac.
- [ ] Read the whole proposal PDF once. Only page 1 has been checked visually.
- [ ] Submit the proposal PDF and the schedule PDF to Gradescope as **two separate group submissions**.

### Elevator pitch
- [ ] Sign up for the Week 8/9 TA check-in (signup is announced on Piazza) and do a group dry run of the pitch there.
- [ ] Each member records their own 2–3 minute YouTube video: just talking, with no slides. Submit the link on Gradescope individually. Use `pitch/elevator_pitch.md` as talking points, not a script.

### Optional
- [ ] Make a `.key` of the slide: open `slides/Q2_Seven_Week_Plan.pptx` in Keynote, then File → Save. Claude couldn't do this because macOS blocked it from controlling Keynote. To let it next time, allow the terminal under System Settings → Privacy & Security → Automation.
- [x] `q2_proj/` committed on branch `q2-proposal` and pushed to GitHub; merge it into `main` (pull request) when the group agrees.

## The plan (what the proposal commits to)

- **Goal:** one general TGLF surrogate trained on about 1M TGLF runs (every input varied), then fine-tuned on the 43 SAT3 CGYRO cases Hypothesis: it performs similarly to TGLF (R² ≥ 0.99 vs. TGLF; MARE vs. CGYRO within 5 points of TGLF-SAT2's), with a massive speed-up as the key benefit (≥ 10⁴× in batches); beating TGLF against CGYRO is a stretch goal (TGLF-SAT2's mean errors are 19.0 / 24.8 / 46.1% for Q_i / Q_e / Γ_e), with calibrated 90% error bars.
- **Weeks 1–2:** each person trains one model on the same split. Ketan: conditional VAE ensemble (Q1 best). Jaden: MLP, plus the shared evaluation harness. Jay: TGLF-NN (Meneghini et al. 2017). Whole group: TGLF-WINN (Cao et al. 2026).
- **Weeks 3–4:** each person fine-tunes their own model on CGYRO, all on the same leave-cases-out folds, and the group fine-tunes TGLF-WINN. Jay also runs TGLF-SAT3 on the 43 cases and checks the physics trends. At the end of Week 4 the group meets, compares all four, and picks the final model.
- **Week 5:** final review with the mentors; freeze the results; rerun the pipeline from scratch.
- **Weeks 6–7:** poster and final report.

## Context and decisions so far

- **"TGLF Win" means TGLF-WINN** (Cao et al. 2026, `papers/Cao_2026_nf.pdf`), not TGLF-NN. TGLF-NN (Meneghini 2017) is the fourth model.
- **Template:** the official course template is `DSC_Capstone_LaTeX_Template.zip` (from the course Overleaf). Its instructions for the Q2 proposal are no abstract, no website link and no code link, with the mentors listed last. `proposal/style/` is the template's own, unchanged.
- **Mentors on the author line:** Igor Sfiligoi, Jeff Candy, Emily Belli (General Atomics).
- **Background numbers** come from the Q1 report (`q1_final/report/report.tex`): 75,928 Q1 TGLF runs; the Q1 best model explained 99.2–99.8% of TGLF's variation on one discharge; its error bars covered 42–64% on a second discharge; TGLF misses CGYRO by 19–46% on average.
- **Shared doc:** a planning doc in Claude Docs, "Q2 Project Proposal: Seven-Week Plan" (https://claude.ai/artifact/Gs753AxVxUAPi6nmx39YWX), mirrors this plan with a roadmap drawing. It has one open comment about the fourth model, which is now resolved in practice (TGLF-NN).

## How to rebuild

```bash
# proposal (needs the Fira Code font; Overleaf has it)
cd q2_proj/proposal && latexmk -xelatex proposal.tex && latexmk -c
# schedule
cd ../schedule && pdflatex schedule.tex && rm -f schedule.aux schedule.log
# slide
cd .. && python3 slides/make_plan_slide.py slides/Q2_Seven_Week_Plan.pptx
```
After editing `proposal.tex`, rebuild the Overleaf zip: copy `proposal.tex` as `report.tex`, then zip it with `reference.bib` and `style/`.
