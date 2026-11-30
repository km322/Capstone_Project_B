# Elevator pitch: talking points

Each member records their own 2–3 minute YouTube video: just talking, with no slides or graphics. Use these points as a guide, not a script, and put them in your own words. A dry run comes first, at the Week 8/9 TA check-in.

Grading (TA, 6 points): 2–3 minutes; clear and not scripted; introduces the area to a general audience; says why it is interesting; states the specific problem; says how we approach it and how we measure success.

## 1. Context (about 30 s)
- Fusion power works by holding a plasma hotter than the Sun's core inside a magnetic doughnut called a tokamak.
- Whether it works depends on how fast turbulence leaks heat out of that plasma.
- Designing a plant or steering a live plasma means predicting that heat leak thousands of times.

## 2. Complication (about 40 s)
- The accurate way is a full turbulence simulation (CGYRO): about a day on more than a thousand processors, per prediction.
- So physicists use a fast approximation, TGLF (about a third of a second), and neural networks that copy TGLF in microseconds.
- Two problems:
  - A network that copies TGLF copies its mistakes. TGLF is off by 19 to 46 percent on average compared with the full simulations.
  - Networks trained on one kind of plasma break on another. In our first quarter, our best model's error bars went from covering 90 percent of cases to as few as 42 percent on a second experiment.

## 3. Question (about 20 s)
- Can we build one model that works across many plasmas, predicts about as well as TGLF, and runs about a hundred thousand times faster?
- The broader version: can a model trained on lots of cheap, approximate data be corrected with only a few dozen expensive, accurate examples?

## 4. Hypothesis and how we will know (about 40 s)
- First, train on about a million TGLF runs in which every input varies. Compare four models: our variational-autoencoder ensemble, a standard neural network, and two published architectures, TGLF-NN and TGLF-WINN.
- Then fine-tune each model on the 43 full simulations we have, and pick whichever comes closest on cases it never saw.
- Hypothesis: the model performs about as well as TGLF, and its big win is speed.
- How we measure success:
  - It reproduces TGLF on runs it never saw (R² of at least 0.99).
  - Against the full simulations, its error is within a few points of TGLF's.
  - It is at least 100,000 times faster than TGLF.
  - Its 90 percent error bars contain about 90 percent of the true values.
  - Stretch goal: the CGYRO fine-tuning makes it more accurate than TGLF.

## 5. Close (about 10 s)
- If it works, studies that need millions of TGLF calls take minutes instead of days, with error bars physicists can trust.

## Practice tips from the assignment
- Make 4–5 slides just for practice; they are not part of the pitch.
- Practice out loud and say it a little differently each time. Do not memorize it.
- Examples: https://www.youtube.com/watch?v=OcSWT5ze1i8, https://www.youtube.com/watch?v=lJg6p_GFtU4; guidance: https://youtu.be/5O1MVncfbf4
