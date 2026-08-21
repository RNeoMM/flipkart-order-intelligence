# Fresh-conversation state transcript

A new graph invocation is started with no previous state.

**User:** And what risk bucket is that order in?

**State check:** `last_order_features` is absent/reset, so the assistant does not silently reuse the old order context.

**Expected behavior:** request the missing order information rather than inventing a risk score.
