# Attention is all you in ClashRoyale need

[简体中文](README.md) · [Download Entity v2 weights and the policy interface](https://github.com/Superbaaaaber/Attention-is-all-you-in-ClashRoyale-need/releases/tag/entity-v2-106780410) · [October baseline](#october-baseline)

Entity v2 is a recurrent reinforcement-learning policy for Clash Royale. It decides whether to wait, play a card, or use an ability. When it plays a card, it also chooses where to put it. The model was trained and evaluated in a simulator.

## Why I switched to an Entity Transformer

The October model split the board in two. A CNN read a 32 × 18 grid, a Transformer read a list of units, and a fusion layer combined their outputs before the LSTM. A decision often depends on which units are fighting, where they are, what I can play, and what the opponent has already shown. Under the old design, the fusion layer had to piece those relationships back together after the two branches had each compressed their inputs.

Entity v2 puts units, cards, abilities, and public opponent history in the same attention sequence. The grid only comes back at the end, when the model needs to score deployment cells. I also trimmed the observations: if the environment already knows a unit is slowed, give the model that flag rather than asking it to infer the slowdown from motion. Keep what adds information, and leave hidden information such as the opponent's unrevealed hand for the policy to infer. At 128 unit slots, the compact Plan C observation went from 50,683 bytes in the wider v2.5 format to 15,995 bytes per player per step, including the legal placement mask.

Watching the two models play, what surprised me was how quickly Entity v2 reacted when the board changed, and how much better it handled different decks and placements. The released checkpoint looked clearly stronger to me despite using only **38% of the October model's parameters** (13.32M vs. 35.38M). That's what made me rename the repo. It's an observation from watching simulator games, not a controlled comparison of the two architectures or a test of generalization to held-out decks.

The recorded test compares two checkpoints of the **same** Plan C architecture. On the internal simulator's 261212 balance version, the 106.78M-step release played the 89.04M-step checkpoint. Decks came from the training pool, and each opening was played twice with the sides swapped. In the first 2,400 games, the release went **1,267–1,132–1**, for a **52.8% score** counting draws as half a point. The checkpoints differ in training length and settings, so this test doesn't isolate any one change or tell us how the model would do on the official ladder.

## Inside the released checkpoint

`EntityV2-106780410-plan-c-public.pt` is the Entity v2 / Plan C PPO checkpoint at **106,780,410 steps**, **2,716 updates**, and **13,320,277 trainable parameters**.

1. **Tokenize the observation.** Each unit gets its own token with an ID, coordinates, status, and 30 compact combat features. The observation allows up to 128 unit slots. The four cards in hand, the next card, abilities, the opponent's revealed card history, pending actions, and the previous action also get tokens. The player's deck is pooled into the global token. Tokens with coordinates get positional encodings, and attention ignores empty slots.
2. **Encode relationships within the current step.** The Transformer has **6 layers, width 256, 8 attention heads**, and a 1,024-wide feed-forward network per layer. Attention between tokens with coordinates gets a learned relative-position bias. Unit pairs get an additional interaction bias based on combat features.
3. **Carry information across steps.** The global token, per-side mean pooling over units, a board-wide max pool, and the hand representations form a summary. An attention pool over the opponent's revealed cards contributes to the same summary. A **768-unit LSTMCell** reads it and passes its hidden and cell states to the next decision.
4. **Pick the action, then the cell.** The action head scores wait, four playable hand slots, and up to two ability slots, masking illegal actions. If a card is selected, the LSTM state and that card's representation condition 576 cell queries. A **2-layer, width-128, 4-head** cross-attention head reads the encoded tokens and scores the **32 × 18** cells. Illegal cells are masked when sampling for that card. Wait and ability actions do not use a cell. A separate value head estimates the current position.

## Download and run the smoke test

The [Entity v2 release](https://github.com/Superbaaaaber/Attention-is-all-you-in-ClashRoyale-need/releases/tag/entity-v2-106780410) includes the weights, an engine-independent policy and environment interface, the observation schema, and SHA-256 checksums. All 203 tensors were checked against the original. The exported and original policies gave byte-identical outputs and recurrent states on two synthetic CPU steps. That checks export parity, not gameplay.

Extract `entity-v2-policy-interface.zip` and run the following with Python 3.10+ and PyTorch 2.6+:

```bash
python smoke_test.py path/to/EntityV2-106780410-plan-c-public.pt
```

Start with `observation_schema.json` and `policy_api.py` if you're connecting your own backend. Match the unit and card IDs, observation encoding, player perspective, timing, and legal-action masks. Carry the recurrent state across steps and reset it at the start of each match. The weights can initialize a new training run, but the release has no optimizer state and cannot resume update 2,716 exactly.

The game engine source, CRLive, raw replays, and training data are not included. Running matches or training requires a compatible backend.

## October baseline

The notes and demos below are for the earlier **CNN + Transformer** model, not Entity v2. The [full October archive in Chinese](README.md#旧版-cr-rl-训练记录) has the original commands, configuration overrides, and training notes.

<p align="center"><img src="docs/ai_vs_bc.gif" width="520" alt="The October PPO policy beats the behavior-cloning baseline 3–0"></p>

Blue is the PPO policy; red is the behavior-cloning baseline. The match ended 3–0 after about 2½ minutes, shown at 5× speed. The [second demo](docs/ai_vs_self.gif) shows both sides using the same Graveyard deck in self-play. These are simulator renders rather than screenshots from the game client.

### Training notes

- **Imitation first.** The behavior-cloning model trained on about 250,000 high-level matches. It predicted the next human card about 65% of the time; roughly 60% of placements were within one cell.
- **Fixed opponent, then league self-play.** In the first 50M PPO steps, the policy went from 45% to 89% wins against the fixed cloning baseline. The league then mixed current-policy self-play (80%) with games against historical snapshots (20%). Decks came from a pool of 505, with harder opponents sampled more often.
- **Widening mid-run.** Around 680M steps, the network grew from 14.67M to 35.38M parameters, including an increase in LSTM width from 768 to 1,536. The expansion was designed to preserve the policy's behavior at initialization, so training could continue without a restart.
- **What went wrong.** A sixfold learning-rate increase stalled progress; paired, side-swapped matches made small changes easier to measure. Hero abilities remained rare even after missing observation fields were added. There was also a bug that swapped historical opponents mid-game while crediting the result to the original snapshot.

The October checkpoint won 92–98 out of 100 simulator games against the imitation model in the reported tests, and about 58% against its own 248M-step snapshot. Those are simulator matchups, not results against human players.

### Legacy checkpoints and code

| Checkpoint | Description |
| --- | --- |
| `ppo_step724051358.pt` | October 31 PPO model, 724M steps, 35.38M parameters, FP32 |
| `bc_v2_ft3.pt` | Earlier behavior-cloning model, 14.67M parameters; PPO starting point and KL reference |

Use the legacy `Net` and `load_weights` for these files, rather than the Entity v2 interface. The old policy reads a rasterized board and unit list, uses a 1,536-unit LSTM in the final PPO checkpoint, and acts every 0.25 seconds in its simulator. The repository's `cr_ai/train/`, `cr_ai/eval/`, and `scripts/` directories contain the October training, evaluation, and launch code. The [legacy usage section](README.md#如何应用这个模型) has the loader and action-format examples.

## License

See [LICENSE](LICENSE). This is an independent project and is not affiliated with Supercell. Clash Royale is a Supercell trademark.
