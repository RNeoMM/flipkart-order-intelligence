# Multi-turn state transcript

**Turn 1 — User:** Is this order likely to be returned?

**State:** `last_order_features` is stored in the graph state.

**Turn 2 — User:** And what risk bucket is that order in?

**Expected routing:** `return_risk`; the graph reads the previous turn's `last_order_features` instead of asking for the order fields again.

**MOCK_LLM answer:** Estimated return probability is 66.8%, classified as High risk.
