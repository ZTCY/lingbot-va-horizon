# How Far Should a World Action Model Predict?

**An Empirical Study of Horizon Length in LingBot-VA**<br>
Zheng Tse Chi Yan · Engineering report · December 2026

[**Read the report (PDF)**](Horizon.pdf) · [Reproduce Table 1](#reproduce-table-1) · [Decision traces](sample) · [LaTeX source](tex)

How much time does a robot save by replanning less often? In this pilot, longer horizons reduced average wall time, but **15 fewer calls cost an extra 26.2 seconds** on one task. The traces separate generation time from the remaining rollout costs.

[![Mean wall time fell from 1,965.7 to 171.2 seconds. Only K=4 solved all four tasks. K=6 and K=8 each solved three, missing different tasks.](figures/sweep.svg)](Horizon.pdf)

## What changed with the horizon?

Each call predicts **K visual frames** and supplies **4K action slots**. A longer sequence delays the next correction from fresh observations. This experiment measures the joint effect of both changes in a synchronous runner.

- **Cost per call varied.** On task 1, increasing K from 2 to 4 reduced calls from 37 to 22. Generation time rose from 9.89 to 17.20 seconds per call, and the robot took 50 more steps. Both attempts succeeded.
- **The completion requirement changed the choice.** When three of four tasks sufficed, K=8 had the lowest total time per success at 228.3 seconds. Requiring all four left K=4 at 496.1 seconds per success. Both figures include time spent on failed attempts.
- **The task mattered.** At K=6 the robot timed out on the microwave task. At K=8 it finished that task in 294 steps but timed out on task 0.

> **Scope** · Each task used one fixed starting state and seed across all five settings. These results describe four LIBERO-10 tasks on one RTX 4080 SUPER. A single outcome changes the observed completion rate by 25 percentage points.

## Inside one decision

The read-only tracer links generation, executed actions and the next observation. In this example the first call skips four initialization slots and the final call leaves six unused. Counting every generated slot would overstate the number of executed actions.

![LingBot-VA control loop and tracer for task 0 at K=4. The robot executed 358 steps from 23 calls.](figures/tracer.png)

<details>
<summary><strong>Prediction errors · wrist images and latent traces</strong></summary>

The [archived wrist-camera example](figures/visual_drift.png) compares 316 predicted and observed images from a separate rollout. The orange overlay marks large pixel errors.

In the pilot, 1,022 of 1,046 decisions had a matching observation. Four initialization calls and the final call of each episode could not be scored. All calls count toward time. The traces do not establish that drift caused failures.

![Latent L2 error for tasks 0 and 9 at K=6 and K=8](figures/figure3.png)

</details>

## Reproduce Table 1

From the repository root, use Python 3.11 or later. The analysis uses the standard library and the included CSV files. No GPU, model download or network access is needed.

~~~sh
python reproduce.py
~~~

The script checks the decision aggregates against all 20 episode summaries and prints the cost table, L2 distance and cosine similarity.

| Input | Contents |
| --- | --- |
| [Episode summaries](sample/tracer_episode_summary.csv) | 20 rows with task, seed, horizon, outcome, steps and timing |
| [Decision records](sample/tracer_decision_points.csv) | 1,046 calls with action counts, timing and alignment metrics |

<details>
<summary><strong>Build the four-page PDF</strong></summary>

Place icml2026.sty and icml2026.bst from the [ICML 2026 template](https://media.icml.cc/Conferences/ICML2026/Styles/icml2026.zip) in the tex directory. From the repository root, run the following with [Tectonic](https://tectonic-typesetting.github.io/) installed. The first build may download TeX packages.

~~~sh
cd tex
tectonic main.tex
~~~

The output is <code>main.pdf</code>. The [archived report](Horizon.pdf) uses the ICML workshop layout and retains its working-draft notice.

</details>

## Trace analysis

The [tracer](horizon_preflight/tracing.py) classifies execution boundaries, records predicate transitions and measures agreement between predicted and observed latents. Run the tests and regenerate the plots from the repository root.

~~~sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python chart.py
python draw_results.py
python draw_tracer.py
~~~

The overview is written to [figures/sweep.svg](figures/sweep.svg). The latent plots and tracer diagram are written to build/. The wrist-camera comparison is supplied as a finished figure. Raw camera recordings, the rollout runner and model weights are excluded.

[Upstream LingBot-VA](https://github.com/Robbyant/lingbot-va) · [LIBERO-Long checkpoint](https://huggingface.co/robbyant/lingbot-va-posttrain-libero-long/tree/0e89d1e753019988aba484e8da2dc0810e264d9f)

## Licensing

- **Code** · The original tracer, analysis scripts and tests are licensed under [Apache 2.0](LICENSE).
- **Report and figures** · The original text of [Horizon.pdf](Horizon.pdf), its LaTeX source text and original figures are licensed under [CC BY 4.0](LICENSES/CC-BY-4.0.txt). Credit Zheng Tse Chi Yan, link to [the report](https://github.com/ZTCY/lingbot-va-horizon) and [the license](https://creativecommons.org/licenses/by/4.0/), and indicate any changes.
- **Data and third-party materials** · These grants exclude the sample CSV files, third-party images and camera frames, model weights, templates and upstream software. Their respective terms apply. No separate data license is granted here.
