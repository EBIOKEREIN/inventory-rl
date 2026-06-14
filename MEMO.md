<!-- Okerein Emmanuel Ebipade — Student ID 261267897 -->

# Memo: Should we deploy a reinforcement-learning agent for inventory ordering?

*Prepared by Okerein Emmanuel Ebipade (Student ID 261267897)*

**To:** Supply Chain & Analytics leadership
**From:** Decision Sciences
**Re:** Replenishment policy — deploy / shadow / reject

**Recommendation:** adopt the tuned (s, S) rule now, run the learned agent in
shadow mode alongside it, and keep it out of the live ordering loop for now.

---

## What we did and what we found

We built a simulator of our once-a-day reordering problem for a single SKU and
compared four ordering policies on profit over a 90-day quarter: a simple rule of
thumb, two tuned inventory heuristics, and two machine-learning agents (a
lightweight Q-learning agent and a deep-RL DQN agent). Three conclusions came out
of it.

Adopt the tuned (s, S) heuristic. It earned the most profit in every scenario we
tested, carried the least inventory, and is simple enough to explain in a
sentence — when stock falls to *s*, top it up to *S* — so anyone can audit it. If
our current ordering is looser than this, moving to a properly tuned (s, S) is the
quick, low-risk win on its own: it beat random reordering by roughly 70% in
simulation, with no black box involved.

Shadow the learned agent rather than deploying it. Run it in parallel on live
data, log what it would have ordered, and compare it to the (s, S) rule over a
full demand cycle. Promote it only if it shows a steady edge and survives the
stress tests below.

Don't pursue deep RL (DQN) for this. It was the weakest of the learners and the
least transparent, so it adds cost and risk here without anything to show for it.

## Why not just deploy the learning agent

Two reasons, both in the [results](README.md#5-results).

It doesn't beat the heuristic — it copies it. With no prior knowledge, the
Q-learning agent worked out the (s, S) structure on its own, which is a good sign
that the problem is set up sensibly. But it only reached about 90% of the tuned
heuristic's profit (2,211 vs 2,464 a quarter) and served fewer customers (85% vs
91% fill). Spending model-risk and governance effort to run a black box that
loses to a transparent rule isn't a good trade.

It's fragile where it counts — when conditions change. We froze each policy and
tested it on situations it never trained on. When the supplier slowed down (lead
time doubled), the learned agent's profit fell 56%, against 40% for the heuristic.
It had quietly memorised our current delivery timing and broke when that timing
moved. In a real supply chain — promotions, shortages, seasonal swings — that's
the kind of failure that surfaces at the worst possible moment.

## The risk worth remembering: it optimises what we tell it to

The most useful thing we learned isn't a number. We handed an agent a slightly
wrong cost sheet — holding cost set too low, an easy clerical slip — and let it
optimise. It learned to hoard 2.5× the inventory and ran a 99.6% service level. On
every dashboard it would have looked excellent, while it quietly destroyed about
30% of true profit in tied-up capital. An RL agent is only as good as the reward
behind it, and a nice-looking dashboard metric like service level is the wrong
thing to optimise. Whatever we deploy has to be governed on profit under audited
costs, not on service or any single proxy.

## Guardrails, if and when we shadow it

- Hard order caps and capacity limits on every recommendation — already enforced
  in the simulator, where it clipped 5% of the agent's orders. No autonomous order
  can exceed a human-set ceiling.
- Human sign-off on any unusually large order.
- Drift monitors on demand level and supplier lead time, with an automatic
  fallback to (s, S) when inputs move outside the trained range — the exact
  scenario that broke the agent.
- Govern on realised profit under the audited cost sheet, not fill rate, and
  revisit the cost assumptions on a schedule.
- Scheduled retraining as demand patterns move, with the same out-of-sample and
  stress tests gating each promotion.

## Where this leaves us

The work has already earned its keep: it gave us a robust, explainable (s, S)
policy we can deploy with confidence, and a clear read on where learning-based
ordering helps and where it doesn't. The learned agent showed one genuine
advantage it was reaching for — adjusting orders for weekend demand — which is
worth shadowing to see whether it holds up. But it isn't ready to place orders,
and the deep-RL version isn't worth chasing here. Deploy the rule, shadow the
agent, govern on profit.
