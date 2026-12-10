# Evaluation notes

## Feature availability

| Feature family | Example | Why include it? |
|---|---|---|
| Booking timing | Days between booking and arrival | Longer lead times leave more opportunity for plans to change. |
| Booking economics | Quoted nightly rate and deposit requirement | Price and commitment can be relevant, but they are not causal evidence. |
| Itinerary and customer history | Stay length, guest count, prior cancellations | Describe booking size and only use history assumed known at booking. |
| Booking context | Hotel type and channel | Compare patterns across different booking contexts. |
| Excluded | Final status, label-resolution date | These are known after booking. Resolution date is used only to determine whether a training label would have existed at the cutoff. |

## What the demo does not establish

- The data generator hard-codes several relationships, so the ranking scores do not establish how a model would work with real hotels. The held-out bookings all have simulated outcomes by construction; a real evaluation must wait for the test labels to mature.
- Excluding unresolved bookings near the cutoff can change the training mix, particularly for long lead times. A real study should try multiple chronological cutoffs and report performance and coverage by lead-time band, hotel, and channel.
- These scores are not calibrated probabilities. To choose an operational threshold, set aside a later **validation** window, compare options at the actual review capacity or error costs, then report performance on an untouched test window.
- This is a review-prioritisation example, not a pricing, cancellation, or overbooking recommendation.
