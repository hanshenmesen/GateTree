# GateTree: Gated Context Sharing for Adaptive Multi-Agent Collaboration

**ICLR 2027** · [Paper on OpenReview](https://openreview.net/forum?id=3HQHUVYUNk) · [Results](#main-results) · [Citation](#citation)

Chen Han, Xijin Tang, Wenxiang Jiao, Yuan Lu, Guo Yi

**When should one agent trust another agent’s findings?** Suppose two agents are fixing the same bug. One finds a regression test and passes it with its patch. The other agent has since changed the implementation. The test is worth sharing, but the passing result applies only to the patch that was tested.

GateTree connects two decisions that arise throughout a task. **Which findings still apply to this branch? What should the branch do next?** New evidence can change the plan, and the revised plan guides which evidence the agent receives next.

![GateTree architecture showing two parallel branches, GateAgent’s shared evidence records, and the adaptive planner](assets/gatetree.png)

## How GateTree works

1. **Explore two solution paths.** A conservative branch refines a candidate while preserving verified progress. An exploratory branch tests alternative hypotheses. Each can submit a complete solution.
2. **Check shared evidence.** GateAgent tracks the source, scope, and revision of each record. It flags conflicting or superseded findings and checks which records apply to the receiving branch.
3. **Revise the plan and select context.** The planner uses local feedback and peer evidence to update goals and verification steps. GateAgent then selects records for the next step within a token budget. In the example above, the second agent can reuse the regression test and run it against its own patch.

## Main results

GateTree achieved the highest average Pass@2 across the three benchmarks on both backbones among the methods evaluated. Inference cost was **30.17% lower on average** relative to the strongest Pass@2 baseline in each benchmark and backbone setting.

| Backbone | SWE-bench Pro | HLE (text only) | GAIA2 | Mean Pass@2 | Mean cost/task |
| :--- | ---: | ---: | ---: | ---: | ---: |
| GLM-5.2 | 59.19 ± 0.93 | 57.09 ± 0.83 | 57.13 ± 0.98 | **57.80%** | $0.77 |
| DeepSeek-V4-Pro-0813 | 60.28 ± 0.89 | 60.09 ± 0.84 | 51.63 ± 0.98 | **57.33%** | $0.31 |

Pass@2 measures the percentage of tasks solved by at least one of the two submissions. Benchmark columns show mean ± standard deviation over three evaluations. The last two columns weight the three benchmarks equally. See Table 1 for per-submission success rates and baseline comparisons.

### When does selective sharing help?

On a separate 200-task SWE-bench Pro subset with DeepSeek, GateTree reached **55.17%** Pass@2 over three runs. Replacing active context management with passive sharing reduced it to **43.50%**, a drop of 11.67 percentage points.

In a controlled study with 96K tokens of shared history and just 5% relevant evidence, GateAgent reached **55.50%** Pass@2 versus **43.50%** for reading the full context. At 50% relevant evidence, reading the full context was more accurate at every tested length.

## Citation

```bibtex
@inproceedings{han2027gatetree,
  title     = {{GateTree}: Gated Context Sharing for Adaptive Multi-Agent Collaboration},
  author    = {Chen Han and Xijin Tang and Wenxiang Jiao and Yuan Lu and Guo Yi},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=3HQHUVYUNk}
}
```
