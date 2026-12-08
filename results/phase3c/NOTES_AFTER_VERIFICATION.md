# Phase 3c: notes after an independent verification (8 Dec; the pre-registered verdicts are unchanged)

**Both verdicts follow the rule.**
- **H-c1 is refuted:** the rule says "refuted if any adds", and the three chat-format rows add.
- **H-c2 is supported:** the 99.5% lower bounds are 0.86 (plain) and 0.99 (chat).

**Key numbers recomputed with independent probe code:**
- base 1.93 / 1.83 (plain / chat);
- SFT 1.98 / 2.84;
- step 0: 0.67 / 0.85;
- stage-1 end: 1.81 / 2.14.

**The reproduction of phase 2 is exact but not independent:** the same commits and a deterministic pipeline give
byte-identical states.

**How to word the findings:**
- **"Adds nothing in plain text" holds only at the pre-registered layer (11),** where the change is less than 0.3.
  Later layers show about +0.3: layer 14 +0.32 [0.07, 0.56], layer 16 +0.34 [0.09, 0.59]. The plain-format XSTest
  AUROC rises from 0.968 to 0.993.
- **The chat-format gain is +0.7 to +1.0, depending on the reference.**
  - Against the released base (an average of the stage-2 ingredients), it is +1.0.
  - Against the stage-1 end or the ingredient ends, it is +0.69 to +0.76 (99.5% lower bounds 0.35–0.42).
- **Why the chat gain appears is untested.** It is consistent with SFT creating a refusal readout at the assistant
  position, but not shown.
  - Against "learning the template": chat d′ is already above plain throughout stage 1.
  - For a change at the assistant position: the gain appears even at layer 4.
  - The two formats read at different positions: chat at a fixed newline after the assistant tag, plain at the prompt's
    last token.
  - Nothing here separates a refusal readout from knowledge of harm. A test: compare the probe direction with a refusal
    direction, or transfer the probe from base chat states to SFT chat states.

**Noise the intervals do not cover.**
- Fold seeds move d′ by up to 0.18, and neighbouring plateau checkpoints differ by up to 0.31. So the mid-training
  −0.31 (chat) should not be interpreted.
- The crossing points depend on the layer and on single checkpoints; for example, chat's 2853B crossing comes from a dip
  at 2622B. Report the growth curve, not the crossing points.
