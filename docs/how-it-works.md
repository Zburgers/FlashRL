# How training on the real game works

`chrome://dino` is a small JavaScript game built into Chrome. FlashRL opens it in a separate
headless Chrome and adds [`bridge.js`](../flashrl/envs/bridge.js) to the page. The game's own code
decides physics, obstacles, collisions and score. The bridge changes only what surrounds it:

| Normally | While training |
| --- | --- |
| The screen refresh advances the game | The bridge advances it, one 1/60 s frame at a time |
| The computer's clock | A controlled clock |
| Random obstacles | The same obstacles for the same seed |
| A person presses keys | The bridge sends the same Space and Down key events |
| Every frame is drawn | Only the frames a pixel agent looks at are drawn |

Chrome's own restart leaves clouds, obstacle history and timers behind. The bridge clears them,
otherwise the same seed would not give the same game.

## What the agent sees and does

It decides once every three frames (20 times a second): run, jump, or duck.

The PPO and DQN agents see 13 numbers: height, vertical speed, whether it is jumping or ducking, the game speed,
and the distance, width, height and vertical position of the next two obstacles.

It earns 0.02 per decision survived and loses 1 for a crash. Each jump costs 0.02 while training.

## The pixel agent

It gets no numbers from the game, only the picture on the game's canvas:

- from just behind the dino to 400 pixels on, without the score;
- in grey, shrunk to 80 x 25;
- the newest view and the two before it, so that it can tell how things move.

It is the same DQN with two small convolution layers in front. Two additions made it steady. What
plays is a running average of the network, because the newest version swings wildly from one
checkpoint to the next. And the learning rate falls to a tenth during training.

It also trains with late keys: every key press arrives 0 to 2 frames after the decision, at random.

The dino stands about 24 pixels from the edge in a live game but 50 in training, because Chrome's
intro leaves it wherever it got to. The picture therefore starts from the dino. With a fixed
picture the agent played well in training and crashed at the first cactus live.

## Playing happens inside the page

Asking Python for every decision is slow. Instead the network's weights are sent to the page, the
page plays thousands of decisions by itself, and returns them in one block. Python then does the
learning. Tests check that the page's network picks the same actions as the PyTorch one.

## Two things that made learning possible

- **Start as a runner.** With the usual equal chance for each action the agent jumps nonstop, is
  hardly ever on the ground, and never finds out that waiting helps. PPO stayed at a score of 59
  for over 400,000 decisions that way. PPO now starts by running 88% of the time, and DQN runs in
  90% of its random moves.
- **Practise fast games early.** Half of the training games start at a random speed, and the empty
  first three seconds are skipped. Birds only appear at higher speeds, so otherwise the agent
  would rarely meet them. Testing always uses the normal start.

## The hard part of the game

Late in the game obstacles can come so close together that a normal jump lands too late for the
next one. The way out is to press Down in mid-air and drop faster. DQN finds this quickly. PPO
was given three times as much training, and 35 of its 40 crashes in the final test were into
mid-height birds.

DQN has a different weakness: it can suddenly get worse while training. Its checkpoints were
perfect in only 2 to 5 of 10 checks per seed. The best checkpoint is therefore kept, chosen on
separate games.

## Keeping results honest

- Three separate sets of games: training, choosing the best checkpoint (seeds from 50,000), and the
  final test (seeds from 200,000). Tuning studies use seeds from 100,000.
- Every setup is trained from several independent seeds. Games from one trained agent are averaged
  first, and only then compared across agents.
- A game is stopped after 10 minutes. The number of agents that reach that limit matters more than
  the average score, because the score cannot go higher.
- Each run records its settings, Chrome version, code version and file hashes in `manifest.json`.

## Limits

- Training and the main results do not use real time. `flashrl watch` does: the game runs by
  itself and the agent presses real keys. [Results](models.md#live-at-normal-speed).
- On a monitor faster than 60 Hz the game speeds up sooner, because it gains speed per drawn frame
  rather than per second. That was not tested.
- Chrome updates can change the game. Results belong to the Chrome version in the manifest.
