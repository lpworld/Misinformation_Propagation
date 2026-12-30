# Analysis Plan of Stage 2 (Full Scale)

The Stage 2 script reads this plan file before it runs, so that the analysis specification is stored with the results.

1. **Gap.** For each scoring rule, the gap of a metric is its mean over low-credibility tweets minus its mean over high-credibility tweets, computed for cascade size, exposure, and time to peak.
2. **Change in the gap.** The gap under a scoring rule minus the gap under the additive rule, paired across replicates.
3. **Scoring rules.** `additive` (baseline), `multiplicative` (F1), `additive_reweighted` (reply weight halved), `ratio_form` (F2), and `reflective_threshold` (F3).
4. **Scale.** 100 replicates, 2,500 seed tweets per credibility class, 50,000 users, and a 1,000-iteration bootstrap over cascades. Exposure and cascade size are the primary metrics.
5. **Decision rule.** The rule is applied to the bootstrap interval of the change in the cascade size gap. An interval of `multiplicative` entirely below zero together with an interval of `additive_reweighted` that includes zero supports the claim, an interval of `multiplicative` that includes zero is a null result, both intervals below zero call for further diagnosis, and an interval of `multiplicative` entirely above zero contradicts the prediction.
