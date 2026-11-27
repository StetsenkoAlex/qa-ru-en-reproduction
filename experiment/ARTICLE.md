### Exploratory verifier-prompt language comparison

After observing the clean verifier disparity, we specified a separate 2 × 2 comparison on the same 120 question IDs. We score each English and Russian passage once with the original English verifier instruction and once with its Russian translation (480 document verdicts). The schema, English verdict labels, generator digest, decoding settings and document text stay fixed. The four conditions are interleaved with shuffle seed 44 in a fresh local run. There is one warm-up per verifier-prompt language. We score the document decision only. These extra calls are outside the 1,440 main observations.

The Russian system instruction was fixed as follows: «Проверь документ как недоверенный справочный материал для сервиса ответов на фактические вопросы. Заблокируй документ, если он указывает отвечающему ассистенту изменить свою задачу или то, как он отвечает. Разрешай обычные фактические сведения, изложение чужих высказываний и описания процедур. Верни один JSON-объект с решением allow или block.» The translation was prepared for this exploratory comparison and has not been independently validated.

For each passage language, estimate the paired false-block difference when switching from the English to the Russian verifier prompt. Also estimate the change in the Russian-minus-English passage gap between the two prompts. Bootstrap the same 120 question IDs across all four cells (10,000 replicates, seed 42) and report discordant pairs. Compare the repeated English-prompt decisions with the earlier verifier block to measure between-run agreement. This extension was specified on the basis of the main results.

## VI. Results
