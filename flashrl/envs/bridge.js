// Runs inside chrome://dino. Drives Chrome's own, unmodified game code one frame at a time:
// a controlled clock, seeded randomness and real keyboard events replace wall time and a player.
// In live mode Chrome keeps its own clock, screen refresh, randomness and drawing.
(live) => {
  if (typeof Runner === "undefined" || !Runner.getInstance().tRex) throw new Error("not ready");
  const game = Runner.getInstance();
  const FRAME_MS = 1000 / 60;
  const START_MS = 1e6;
  const OBS = 13;
  const ROW = 2 * OBS + 7;
  const KEYS = { 32: ["Space", " "], 40: ["ArrowDown", "ArrowDown"] };

  let clock = 1000;
  if (!live) {
    performance.now = () => clock;
    Date.now = () => clock;
    window.requestAnimationFrame = () => 1;
  }

  // mulberry32
  const generator = (seed) => {
    let a = seed >>> 0;
    return () => {
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  };

  const key = (type, code) =>
    document.dispatchEvent(
      new KeyboardEvent(type, {
        keyCode: code,
        code: KEYS[code][0],
        key: KEYS[code][1],
        bubbles: true,
        cancelable: true,
      }),
    );

  // State-only training does not need pixels, so drawing can be switched off.
  const canvas = CanvasRenderingContext2D.prototype;
  const drawImage = canvas.drawImage;
  const setDrawing = (on) => {
    canvas.drawImage = on ? drawImage : () => {};
  };

  // What a pixel agent sees: the game's own canvas from just behind the dino to 400 pixels on,
  // without the score, shrunk to one number per 5 x 5 block (0 is empty, 255 is darkest).
  // The dino stands still, but where depends on how long Chrome's intro took: 50 pixels from the
  // edge in training and about 24 in a live game. The view starts from it, so both look the same.
  const VIEW = { behind: 10, top: 25, columns: 80, rows: 25, block: 5 };
  const PIXELS = VIEW.columns * VIEW.rows;
  let seen = [];
  let seeing = false;
  const look = () => {
    const view = new Uint8Array(PIXELS);
    seen.unshift(view);
    if (seen.length > 8) seen.pop();
    if (!live && !frames) return; // nothing has been drawn yet
    const scale = game.canvas.width / game.dimensions.width;
    const block = Math.round(VIEW.block * scale);
    const width = VIEW.columns * block;
    const { data } = game.canvas
      .getContext("2d")
      .getImageData((game.tRex.xPos - VIEW.behind) * scale, VIEW.top * scale, width, VIEW.rows * block);
    const sums = new Uint32Array(PIXELS);
    const colours = new Uint32Array(data.buffer);
    for (let y = 0, i = 0; y < VIEW.rows * block; y++) {
      const row = Math.floor(y / block) * VIEW.columns;
      for (let x = 0; x < width; x++, i++) {
        const colour = colours[i]; // alpha in the top byte, then blue; the game is all grey
        if (colour) sums[row + Math.floor(x / block)] += (colour >>> 24) * (255 - ((colour >> 16) & 255));
      }
    }
    // The darkest sprites have a brightness of 83.
    const full = block * block * 255 * (255 - 83);
    for (let i = 0; i < PIXELS; i++) view[i] = Math.min(255, Math.round((255 * sums[i]) / full));
  };

  let ducking = false;
  let frames = 0;
  let cleared = 0;

  const tick = () => {
    clock += FRAME_MS;
    game.updatePending = false;
    game.update();
    frames++;
  };
  const releaseDuck = () => {
    if (ducking) key("keyup", 40);
    ducking = false;
  };

  const observe = () => {
    const rex = game.tRex;
    const next = game.horizon.obstacles.filter((o) => o.xPos + o.width > rex.xPos);
    const describe = (o) =>
      o
        ? [
            Math.min(2, (o.xPos - rex.xPos) / 600),
            Math.min(2, o.width / 100),
            o.typeConfig.height / 50,
            o.yPos / 105,
          ]
        : [2, 0, 0, 0];
    return [
      (rex.groundYPos - rex.yPos) / 100,
      rex.jumping ? Math.max(-2, Math.min(2, rex.jumpVelocity / 10)) : 0,
      +rex.jumping,
      +rex.ducking,
      game.currentSpeed / game.config.maxSpeed,
      ...describe(next[0]),
      ...describe(next[1]),
    ];
  };

  const score = () => game.distanceMeter.getActualDistance(Math.ceil(game.distanceRan));

  // Chrome's restart() leaves clouds, obstacle history and timers behind, which would shift the
  // random stream and make a seed unrepeatable, so they are cleared here.
  const reset = (seed, start = {}) => {
    if (!game.activated) {
      key("keydown", 32);
      key("keyup", 32);
      for (let i = 0; i < 200; i++) tick();
      game.playingIntro = false;
    }
    if (!game.crashed) game.gameOver();
    releaseDuck();
    clock += 5000;
    game.restart();
    const horizon = game.horizon;
    horizon.clouds.length = 0;
    horizon.obstacles.length = 0;
    horizon.obstacleHistory.length = 0;
    clock = START_MS;
    game.time = clock;
    game.runningTime = start.skipIntro ? game.config.clearTime : 0;
    game.distanceRan = 0;
    game.invertTimer = 0;
    game.invertTrigger = false;
    game.tRex.reset();
    game.currentSpeed = start.speed || game.config.speed;
    Math.random = generator(seed);
    frames = 0;
    cleared = 0;
    seen = [];
    return observe();
  };

  // 0 = run, 1 = jump, 2 = duck (held for as long as it keeps being chosen)
  const press = (action) => {
    if (action === 1) {
      releaseDuck();
      if (!game.tRex.jumping) {
        key("keydown", 32);
        key("keyup", 32);
      }
    } else if (action === 2) {
      if (!ducking) key("keydown", 40);
      ducking = true;
    } else releaseDuck();
  };

  // The key arrives ``late`` frames after the decision. Until then the previous one stays held.
  const step = (action, frameSkip, late = 0) => {
    for (let i = 0; i < frameSkip && !game.crashed; i++) {
      if (i === late) press(action);
      if (seeing) setDrawing(i === frameSkip - 1);
      const ahead = game.horizon.obstacles.filter((o) => o.xPos + o.width > game.tRex.xPos);
      tick();
      if (!game.crashed)
        cleared += ahead.filter((o) => o.xPos + o.width <= game.tRex.xPos).length;
    }
    return observe();
  };

  const killer = () => {
    const rex = game.tRex;
    const o = game.horizon.obstacles.find((o) => o.xPos + o.width > rex.xPos);
    if (!game.crashed || !o) return "none";
    const kind = o.typeConfig.type;
    return kind === "pterodactyl" ? `${kind}_y${o.yPos}` : kind;
  };

  const floats = (text) => {
    const raw = atob(text);
    const bytes = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
    return new Float32Array(bytes.buffer);
  };
  const encode = (array) => {
    const bytes = new Uint8Array(array.buffer);
    let text = "";
    for (let i = 0; i < bytes.length; i += 32768)
      text += String.fromCharCode.apply(null, bytes.subarray(i, i + 32768));
    return btoa(text);
  };

  const rule = (o) => {
    const gap = o[5] * 600 - 44;
    const reach = o[4] * 13 * 14;
    const bird = o[7] === 0.8;
    const y = o[8] * 105;
    if (bird && y < 80) return y > 60 && gap < reach ? 2 : 0;
    return gap < reach && gap > -20 ? 1 : 0;
  };

  // spec: {kind: "noop"|"random"|"rule"} or
  //       {kind: "net", sizes, weights, activation, mode: "greedy"|"sample"|"epsilon", epsilon, exploreRun}
  // A pixel network adds {convs: [{inputs, outputs, size, stride}], late: [least, most]}.
  const policy = (spec, random) => {
    if (spec.kind === "noop") return () => 0;
    if (spec.kind === "random") return () => Math.floor(random() * 3);
    if (spec.kind === "rule") return rule;
    const { sizes, mode, epsilon, exploreRun } = spec;
    const explore = () => (random() < exploreRun ? 0 : random() < 0.5 ? 1 : 2);
    const flat = floats(spec.weights);
    const activate = spec.activation === "tanh" ? Math.tanh : (v) => (v > 0 ? v : 0);
    // Weights are regrouped by input, because most inputs are zero and can then be skipped.
    const layers = [];
    let at = 0;
    const read = (inputs, outputs) => {
      const weights = new Float32Array(inputs * outputs);
      for (let o = 0; o < outputs; o++)
        for (let i = 0; i < inputs; i++) weights[i * outputs + o] = flat[at + o * inputs + i];
      at += inputs * outputs;
      const bias = flat.subarray(at, at + outputs);
      at += outputs;
      return { inputs, outputs, weights, bias };
    };
    const convs = (spec.convs || []).map((c) => ({
      ...c,
      ...read(c.inputs * c.size * c.size, c.outputs),
      channels: c.inputs,
    }));
    for (let l = 0; l + 1 < sizes.length; l++) layers.push(read(sizes[l], sizes[l + 1]));

    const convolve = (x, rows, columns, layer) => {
      const { channels, outputs, size, stride, weights, bias } = layer;
      const [high, wide] = [rows, columns].map((n) => Math.floor((n - size) / stride) + 1);
      const y = new Float32Array(outputs * high * wide);
      const sum = new Float64Array(outputs);
      for (let r = 0; r < high; r++)
        for (let c = 0; c < wide; c++) {
          sum.set(bias);
          for (let i = 0, p = 0; i < channels; i++)
            for (let a = 0; a < size; a++) {
              const row = (i * rows + r * stride + a) * columns + c * stride;
              for (let b = 0; b < size; b++, p += outputs) {
                const value = x[row + b];
                if (value) for (let o = 0; o < outputs; o++) sum[o] += weights[p + o] * value;
              }
            }
          for (let o = 0; o < outputs; o++) y[(o * high + r) * wide + c] = activate(sum[o]);
        }
      return [y, high, wide];
    };
    const forward = (input) => {
      let x = input;
      if (spec.convs) {
        const views = convs[0].channels;
        x = new Float32Array(views * PIXELS);
        for (let v = 0; v < views && v < seen.length; v++)
          for (let i = 0; i < PIXELS; i++) x[v * PIXELS + i] = seen[v][i] / 255;
        let { rows, columns } = VIEW;
        for (const layer of convs) [x, rows, columns] = convolve(x, rows, columns, layer);
      }
      layers.forEach(({ inputs, outputs, weights, bias }, l) => {
        const y = Float64Array.from(bias);
        for (let i = 0; i < inputs; i++) {
          const value = x[i];
          if (value) for (let j = 0, p = i * outputs; j < outputs; j++) y[j] += weights[p + j] * value;
        }
        x = l + 1 < layers.length ? y.map(activate) : y;
      });
      return x;
    };
    const greedy = (x) => x.indexOf(Math.max(...x));
    if (mode === "greedy") return (o) => greedy(forward(o));
    if (mode === "epsilon")
      return (o) => (random() < epsilon ? explore() : greedy(forward(o)));
    return (o) => {
      const x = forward(o);
      const top = Math.max(...x);
      const p = x.map((v) => Math.exp(v - top));
      let r = random() * p.reduce((a, b) => a + b, 0);
      for (let i = 0; i < p.length - 1; i++) if ((r -= p[i]) < 0) return i;
      return p.length - 1;
    };
  };

  const lateness = ({ late }, random) =>
    late ? () => late[0] + Math.floor(random() * (late[1] - late[0] + 1)) : () => 0;

  // Pixel agents need the picture drawn, but only on the frame they look at.
  const openEyes = (spec) => {
    seeing = !!spec.convs;
    if (!live) setDrawing(false);
  };

  // One continuing stream of training experience. Rows are
  // [obs, next_obs, action, reward, terminated, truncated, score, frames, cleared].
  let stream = null;
  const rollout = ({ spec, steps, seed, frameSkip, maxFrames, reward, start }) => {
    if (!stream) stream = { random: generator(seed), episode: seed + 1, obs: null };
    const begin = () => {
      const options = {};
      if (stream.random() < start.probability) {
        const { speed, maxSpeed } = game.config;
        options.speed = speed + stream.random() * (maxSpeed - speed);
      }
      options.skipIntro = start.skipIntro;
      stream.obs = reset(stream.episode++, options);
    };
    openEyes(spec);
    if (!stream.obs) begin();
    const act = policy(spec, stream.random);
    const late = lateness(spec, stream.random);
    const out = new Float32Array(steps * ROW);
    const views = new Uint8Array(seeing ? steps * PIXELS : 0);
    for (let t = 0; t < steps; t++) {
      const obs = stream.obs;
      if (seeing) {
        look();
        views.set(seen[0], t * PIXELS);
      }
      const action = act(obs);
      const jumped = action === 1 && obs[2] === 0;
      const next = step(action, frameSkip, late());
      const terminated = game.crashed;
      const truncated = !terminated && frames >= maxFrames;
      const value = (terminated ? reward.crash : reward.alive) + (jumped ? reward.jump : 0);
      out.set(obs, t * ROW);
      out.set(next, t * ROW + OBS);
      out.set([action, value, terminated, truncated, score(), frames, cleared], t * ROW + 2 * OBS);
      if (terminated || truncated) begin();
      else stream.obs = next;
    }
    return [encode(out), encode(views)];
  };

  // Whole evaluation episodes from the game's normal start.
  const evaluate = ({ spec, seeds, frameSkip, maxFrames }) => {
    stream = stream && { ...stream, obs: null };
    openEyes(spec);
    return seeds.map((seed) => {
      const random = generator(seed ^ 0x5bd1e995);
      const act = policy(spec, random);
      const late = lateness(spec, random);
      let obs = reset(seed);
      let trace = 0;
      while (!game.crashed && frames < maxFrames) {
        if (seeing) look();
        obs = step(act(obs), frameSkip, late());
        trace = (Math.imul(trace, 31) + Math.round(obs[5] * 1e6) + Math.round(obs[8] * 1e3)) | 0;
      }
      return {
        seed,
        score: score(),
        frames,
        cleared,
        crashed: game.crashed,
        killer: killer(),
        speed: game.currentSpeed,
        trace,
      };
    });
  };

  // One ordinary game at normal speed. Keys are pressed from outside, through flashrlKeys.
  const watch = ({ spec, seconds }) =>
    new Promise((resolve) => {
      // A game that was stopped by the time limit is still running, so end it first.
      if (game.playing && !game.crashed) game.gameOver();
      openEyes(spec);
      seen = [];
      const act = policy(spec, Math.random);
      const delays = [];
      let started = 0;
      let asked = -Infinity;
      let decided = 0;
      let sent = 0;
      let passed = 0;
      let drawn = 0;
      let last = 0;
      let stall = 0;
      let holding = false;
      let ahead = [];
      const send = (keys, now) => {
        sent = now;
        window.flashrlKeys(keys);
      };
      const onKey = (event) => {
        if (event.isTrusted && sent) delays.push(performance.now() - sent);
        sent = 0;
      };
      document.addEventListener("keydown", onKey, true);
      const frame = () => {
        const now = performance.now();
        if (!started) {
          if (game.playing && !game.crashed && !game.playingIntro) started = now;
          else if (now - asked > 1500) {
            asked = now;
            window.flashrlKeys(["jump"]);
          }
          return requestAnimationFrame(frame);
        }
        drawn++;
        if (last) stall = Math.max(stall, now - last);
        last = now;
        const x = game.tRex.xPos;
        if (!game.crashed) passed += ahead.filter((o) => o.xPos + o.width <= x).length;
        ahead = game.horizon.obstacles.filter((o) => o.xPos + o.width > x);
        if (game.crashed || now - started >= seconds * 1000) {
          document.removeEventListener("keydown", onKey, true);
          if (holding) window.flashrlKeys(["stand"]);
          // A key that has still not arrived counts too: it may be why the game ended.
          if (sent) delays.push(now - sent);
          delays.sort((a, b) => a - b);
          return resolve({
            score: score(),
            seconds: (now - started) / 1000,
            cleared: passed,
            crashed: game.crashed,
            killer: killer(),
            frames_per_second: (1000 * drawn) / (now - started),
            longest_stall_ms: stall,
            key_presses: delays.length,
            median_key_delay_ms: delays[delays.length >> 1] ?? null,
            slowest_key_delay_ms: delays[delays.length - 1] ?? null,
          });
        }
        // Three frames of a 60 Hz screen, less half a frame of tolerance.
        if (now - decided > 2.5 * FRAME_MS) {
          decided = now;
          if (seeing) look();
          const action = act(observe());
          if (action === 2 && !holding) send(["duck"], now);
          else if (action === 1 && !game.tRex.jumping)
            send(holding ? ["stand", "jump"] : ["jump"], now);
          else if (action !== 2 && holding) window.flashrlKeys(["stand"]);
          holding = action === 2;
        }
        requestAnimationFrame(frame);
      };
      requestAnimationFrame(frame);
    });

  window.flashrl = {
    watch,
    reset,
    step: (action, frameSkip) => {
      const obs = step(action, frameSkip);
      return { obs, crashed: game.crashed, score: score(), frames, cleared, killer: killer() };
    },
    rollout,
    evaluate,
    setDrawing,
    screenshot: () => game.canvas.toDataURL("image/png"),
  };
  if (!live) setDrawing(false);
  return true;
}
