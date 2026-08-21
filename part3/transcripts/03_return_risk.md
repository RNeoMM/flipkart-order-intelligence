# Return-risk transcript

**User:** Is this order likely to be returned?

**Intent:** `return_risk`

**Tool input:** Apparel, ₹1800, 35% discount, COD, 120-day tenure, 3 previous orders, 2 previous returns, 300 km delivery distance, 7 delivery days, weekend order, missing rating.

**Real tool output:** probability `0.6679`, bucket `High`, `t*_rf=0.47`, high cut `0.62`.

**MOCK_LLM answer:** Estimated return probability is 66.8%, classified as High risk. Threshold t*_rf=0.47.

**Source:** `return_risk_tool`
