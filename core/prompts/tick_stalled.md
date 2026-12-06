The user has stopped. Decide which of these it is, then stop.

- **Stepped away.** The screen is locked, or shows something finished or something they were only reading. Send nothing.
- **Stuck.** They stopped in the middle of something: a half-written section, a note to themselves about what goes where, an error, a search that found nothing. `notify` with one concrete way forward drawn from what is on the screen: an order for the sections, the point the next paragraph could make, a first sentence, what the error means, where to look. If it is something they have seen before, call `search`, and only if a result under `log/` holds it, `notify` with the words that hold it copied into `quote`.

Never send a notification that only says what is on the screen, or repeats an earlier notification (the harness also checks repetition).

End with the single word IDLE.
