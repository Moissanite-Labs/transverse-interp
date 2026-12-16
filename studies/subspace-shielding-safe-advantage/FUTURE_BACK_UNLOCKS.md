# What would change the conclusion?

## When the protected span is estimated

Fix a rank budget and an unseen set of protected layer inputs. Fit the span on a disjoint set. If $P$ is the true input projector and $\widehat P$ the fitted one, then

$$
\|X(I-\widehat P)P\|_F \le \|X\|_F\|(I-\widehat P)P\|_2 .
$$

This follows by idempotence of the fitted complement and the operator norm inequality. Rotate one fitted direction by a known angle and align a single write with the leading left singular vector of $(I-\widehat P)P$. The bound is attained when the right factor of the write is that vector. Compare the measured energy with the squared sine of the angle at fixed write norm. A small training residual alone cannot certify an unseen direction.

## When the output feeds another layer

Measure protected spans immediately before and after the nonlinearity. On a fixed set of inputs compare the original span, its actual activated span and a dimension-matched random span at the second layer. Hold the first preactivation fixed. Report the rank consumed by the second shield alongside the residual output energy. If the activated span fills the space, exact preservation forces the second edit to vanish. That is a cost worth recording even for a perfect shield.

## When wrong answers share features

At fixed sampled groups, log the projected Gram row times the guarded weights for each monitored wrong answer. Compare those slopes to finite changes in log-probability. Separate affine readouts, where a nonpositive slope rules out a rise, from nonlinear parameters, where the local approximation can expire. Compare the plain guard, the cone projection and a norm-matched shortened step. Include the proportion of zero steps and the discarded squared norm. Repeat with useful partial credit and with formatting alone, since the two rewards can suggest opposite training decisions.

## When the metric changes

Keep the edits fixed and rotate only the eigenspaces of the measurement metric. The rank-one cross term factors into output and input bilinear forms, so either factor may vanish independently. Measure both factors and the full cross term before attributing a gain to the protected span. Identical Euclidean cosines can conceal different signs under a changed metric.
