/* The landscape at the top of the home page.
 *
 * Its five places stand above the five steps, "Measure" to "Pump". One
 * place at a time has the light: the step under the mouse, or each one
 * in turn. All that is under the ground comes from one simulated model
 * (`resistivity` and `groundColor`), so the section, the boreholes and
 * the water agree with each other. The numbers are those of a drawing,
 * not of a real place.
 */
const hero = document.querySelector(".wx-hero");
if (hero) landscape(hero);

function landscape(hero) {
  const canvas = hero.querySelector(".wx-land");
  const steps = [...hero.querySelectorAll(".wx-path a")];
  const still = hero.querySelector(".wx-still");
  const ctx = canvas.getContext("2d");
  const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const phone = matchMedia("(max-width: 600px)");

  const ORANGE = "#f7931e";
  const NIGHT = "#04202f";
  const WATER = "#0b6f94";
  const FULL = 80; // Metres, from the surface to a depth of 1.
  const TURN = 5.6; // Seconds of a place, when nobody chooses.
  const END = 99; // A time when each place is complete.
  // Low to high, the colors of the sections of WATex.
  const SECTION = [
    ..."000080 0000d4 0080ff 00ffff 00c080 00ff00".split(" "),
    ..."80c000 ffff00 ff8000 ff0000 900040 600060".split(" "),
  ].map((color) => [0, 2, 4].map((i) => parseInt(color.slice(i, i + 2), 16)));

  /* --- Numbers --------------------------------------------------- */
  const clamp = (v, low = 0, high = 1) => Math.min(high, Math.max(low, v));
  const mix = (a, b, part) => a + (b - a) * part;
  const ease = (v) => clamp(v) ** 2 * (3 - 2 * clamp(v));
  const bell = (v, middle, width) => Math.exp(-(((v - middle) / width) ** 2));
  const chance = (i, j) => {
    // Always the same number for the same place.
    let n = (i * 374761393 + j * 668265263) | 0;
    n = Math.imul(n ^ (n >>> 13), 1274126177);
    return ((n ^ (n >>> 16)) >>> 0) / 4294967295;
  };
  const noise = (x, y) => {
    const [i, j] = [Math.floor(x), Math.floor(y)];
    const [f, g] = [ease(x - i), ease(y - j)];
    return mix(
      mix(chance(i, j), chance(i + 1, j), f),
      mix(chance(i, j + 1), chance(i + 1, j + 1), f),
      g,
    );
  };
  const rough = (x, y) =>
    0.55 * noise(x, y) +
    0.3 * noise(x * 2.1 + 7, y * 2.1) +
    0.15 * noise(x * 4.3, y * 4.3 + 5);
  const sectionColor = (value) => {
    const place = clamp(value) * (SECTION.length - 1);
    const i = Math.min(SECTION.length - 2, Math.floor(place));
    return SECTION[i].map((v, k) => mix(v, SECTION[i + 1][k], place - i));
  };

  /* --- The model of the ground ----------------------------------- */
  // `s` is along the landscape, 0 in its middle, and `d` is the depth.
  // One unit of `s` is as long as 1.82 units of `d`.
  const buildGround = (fractures, clay) => {
    const laterite = (s) =>
      0.095 + 0.025 * Math.sin(s * 5 + 1) + 0.015 * Math.sin(s * 11);
    // The weathered rock is thicker above a fracture.
    const rock = (s) =>
      0.27 +
      0.03 * Math.sin(s * 4 + 2) +
      0.08 * bell(s, clay, 0.1) +
      fractures.reduce((sum, f) => sum + 0.15 * bell(s, f + 0.045, 0.1), 0);
    const along = (f, d) => f + (d - 0.55) * 0.16;
    const inFracture = (s, d) => {
      if (d < rock(s) - 0.05) return 0;
      const bent = s + (noise(s * 30, d * 22) - 0.5) * 0.03;
      return Math.max(
        ...fractures.map((f) => bell(bent, along(f, d), 0.03 - 0.011 * d)),
      );
    };
    const inClay = (s, d) =>
      1 - Math.hypot((s - clay) / 0.13, (d - 0.2) / 0.115);

    // From 0, conductive, to 1, resistive.
    const resistivity = (s, d) => {
      if (inClay(s, d) > 0) return 0.1;
      const layer = d < laterite(s) ? 0.68 : d < rock(s) ? 0.42 : 0.8;
      return mix(layer, 0.24, clamp(inFracture(s, d) * 1.3));
    };

    const groundColor = (s, d) => {
      const [u, v] = [s * 10, d * 5.6];
      const n = rough(u * 1.3, v * 1.6);
      const top = laterite(s) + (n - 0.5) * 0.03;
      const base = rock(s) + (rough(u * 1.1 + 9, v) - 0.5) * 0.07;
      let color;
      if (d < 0.022) color = [92, 66, 44];
      else if (d < top) {
        color = [196 - 46 * n, 98 - 34 * n, 52 - 16 * n];
        if (noise(u * 4.5, v * 6) > 0.74) color = [128, 56, 36];
      } else if (d < base) {
        const part = (d - top) / (base - top);
        const shade = 40 * (n - 0.4);
        color = [
          mix(226, 196, part) - shade,
          mix(180, 166, part) - shade,
          mix(118, 132, part) - shade,
        ];
        // Blocks of rock that are not weathered yet.
        if (noise(u * 1.7 + 3, v * 2.3) > 0.86 - 0.32 * part * part)
          color = [150, 152, 148];
      } else {
        const grain = chance(Math.floor(u * 37), Math.floor(v * 37));
        const light = grain > 0.9 ? 26 : grain < 0.08 ? -22 : 0;
        const joint = (line) => Math.abs((((line % 1) + 1) % 1) - 0.5);
        const broken =
          joint(u * 0.5 + v * 0.75 + n * 1.1) < 0.018 ||
          joint(u * 0.62 - v * 0.42 + n * 1.1) < 0.012;
        color = [104 - 34 * n, 122 - 34 * n, 134 - 32 * n].map(
          (c) => (c + light) * (broken ? 0.62 : 1),
        );
      }
      const clayPart = clamp(inClay(s, d) * 8);
      if (clayPart > 0) {
        const shade = 24 * (noise(u * 0.7, v * 7) - 0.5) + 12;
        color = color.map((c, i) =>
          mix(c, [158, 150, 152][i] - shade, clayPart),
        );
      }
      if (d > base - 0.02 && inFracture(s, d) > 0.35) {
        const piece = noise(u * 5, v * 6);
        color =
          piece > 0.56
            ? [96, 116, 128]
            : [24, mix(120, 150, piece), mix(176, 212, piece)];
      }
      return color;
    };
    return { rock, along, resistivity, groundColor };
  };

  /* --- Drawing --------------------------------------------------- */
  const sheet = (width, height) => {
    const picture = document.createElement("canvas");
    picture.width = Math.max(1, Math.round(width));
    picture.height = Math.max(1, Math.round(height));
    return picture;
  };
  const line = (g, points, color, width = 1) => {
    g.beginPath();
    points.forEach(([x, y]) => g.lineTo(x, y));
    g.strokeStyle = color;
    g.lineWidth = width;
    g.stroke();
  };
  const area = (g, points, color) => {
    g.beginPath();
    points.forEach(([x, y]) => g.lineTo(x, y));
    g.closePath();
    g.fillStyle = color;
    g.fill();
  };
  const disc = (g, x, y, radius, color) => {
    g.beginPath();
    g.arc(x, y, radius, 0, 2 * Math.PI);
    g.fillStyle = color;
    g.fill();
  };
  const oval = (g, x, y, a, b) => {
    g.beginPath();
    g.ellipse(x, y, a, b, 0, 0, 2 * Math.PI);
  };
  const shadow = (g, x, y, a, b) => {
    oval(g, x, y, a, b);
    g.fillStyle = "rgb(4 32 47 / 0.26)";
    g.fill();
  };
  const bar = (g, x, y, width, height, color) => {
    g.beginPath();
    g.roundRect(x, y, width, Math.max(0, height), Math.min(6, width / 2));
    g.fillStyle = color;
    g.fill();
  };
  /** Draw `what` in its own units, with its foot at (x, y). */
  const place = (g, x, y, scale, what) => {
    g.save();
    g.translate(x, y);
    g.scale(scale, scale);
    what();
    g.restore();
  };

  const drawTree = (g, x, y, scale, kind) =>
    place(g, x, y, scale, () => {
      const [dark, middle, light] = kind
        ? ["#2f7d5b", "#46a071", "#79c48c"]
        : ["#3c8650", "#5aa65c", "#93c971"];
      shadow(g, 9, 1, 17, 6);
      area(g, [[-2.4, 0], [-1.2, -18], [1.4, -18], [2.6, 0]], "#6b4a32"); // prettier-ignore
      [[-8, -20, 10], [8, -20, 11], [0, -28, 13]].forEach((q) => disc(g, ...q, dark)); // prettier-ignore
      [[-9, -22, 7.5], [6, -22, 8], [-2, -31, 9.5]].forEach((q) => disc(g, ...q, middle)); // prettier-ignore
      [[-5, -34, 4.5], [-12, -24, 3]].forEach((q) => disc(g, ...q, light)); // prettier-ignore
    });

  const drawHouse = (g, x, y, scale, wall, roof) =>
    place(g, x, y, scale, () => {
      g.fillStyle = wall;
      g.fillRect(-15, -20, 30, 20);
      g.fillStyle = "rgb(4 32 47 / 0.12)";
      g.fillRect(5.4, -20, 9.6, 20);
      area(g, [[-18.6, -20], [18.6, -20], [10.8, -35], [-10.8, -35]], roof); // prettier-ignore
      g.fillStyle = "#5b4030";
      g.fillRect(-3, -13, 6, 13);
    });

  const drawPerson = (g, x, y, scale) =>
    place(g, x, y, scale, () => {
      g.fillStyle = "#173b4d";
      g.fillRect(-5, -18, 4, 18);
      g.fillRect(1, -18, 4, 18);
      bar(g, -7, -37, 14, 21, ORANGE);
      disc(g, 0, -43, 5.6, "#6b4329");
      g.beginPath();
      g.arc(0, -45, 6.4, Math.PI, 0);
      g.fillStyle = "#fff";
      g.fill();
      g.fillRect(-9, -45.5, 18, 2.2);
      // The resistivity meter.
      g.fillStyle = WATER;
      g.fillRect(9, -20, 16, 20);
      g.fillStyle = "#bff0ff";
      g.fillRect(11, -17, 12, 6);
      line(g, [[5, -32], [13, -20]], "#6b4329", 3); // prettier-ignore
    });

  const drawPin = (g, x, y, scale, label, best) =>
    place(g, x, y, scale, () => {
      shadow(g, 0, 0, 7, 3.4);
      g.beginPath();
      g.moveTo(0, 0);
      g.bezierCurveTo(-5, -13, -15, -19, -15, -31);
      g.arc(0, -31, 15, Math.PI, 0);
      g.bezierCurveTo(15, -19, 5, -13, 0, 0);
      g.fillStyle = best ? ORANGE : "#fff";
      g.fill();
      g.strokeStyle = best ? "#8a4203" : WATER;
      g.lineWidth = 1.8;
      g.stroke();
      g.font = "700 15px Inter, system-ui, sans-serif";
      g.textAlign = "center";
      g.textBaseline = "middle";
      g.fillStyle = best ? NIGHT : WATER;
      g.fillText(label, 0, -30.5);
    });

  const drawRig = (g, x, y, scale, depth) =>
    place(g, x, y, scale, () => {
      const top = -112;
      shadow(g, 34, 3, 52, 7);
      g.fillStyle = WATER;
      g.fillRect(12, -24, 46, 12);
      g.fillStyle = "#085877";
      g.fillRect(12, -14, 62, 5);
      area(g, [[59, -12], [59, -33], [70, -33], [77, -22], [77, -12]], ORANGE); // prettier-ignore
      area(g, [[63, -23], [63, -30], [69, -30], [73, -23]], "#d9f2fb"); // prettier-ignore
      [20, 34, 67].forEach((wheel) => {
        disc(g, wheel, -6, 6.5, "#1d2f3a");
        disc(g, wheel, -6, 2.6, "#b9d7e4");
      });
      line(g, [[12, -20], [4, -70]], "#085877", 2.5); // prettier-ignore
      line(g, [[-6, 0], [-6, top]], ORANGE, 3); // prettier-ignore
      line(g, [[6, 0], [6, top]], "#c96c08", 3); // prettier-ignore
      for (let q = 0; q > top + 8; q -= 14)
        line(g, [[-6, q], [6, q - 14], [-6, q - 14]], "#e07f12", 1.3); // prettier-ignore
      g.fillStyle = "#8a4203";
      g.fillRect(-9, top - 4, 18, 6);
      line(g, [[0, top], [0, 0]], "#e9f4f8", 2.6); // prettier-ignore
      // The head goes down with each rod.
      g.fillStyle = NIGHT;
      g.fillRect(-8, top + 14 + (74 * (depth % 0.34)) / 0.34, 16, 13);
    });

  const drawTower = (g, x, y, scale, level) =>
    place(g, x, y, scale, () => {
      const [base, high, radius] = [-60, 40, 25];
      const tank = (top, bottom, left, right) => {
        const color = g.createLinearGradient(-radius, 0, radius, 0);
        color.addColorStop(0, left);
        color.addColorStop(1, right);
        g.beginPath();
        g.moveTo(-radius, bottom);
        g.lineTo(-radius, top);
        g.ellipse(0, top, radius, 7, 0, Math.PI, 0, true);
        g.lineTo(radius, bottom);
        g.ellipse(0, bottom, radius, 7, 0, 0, Math.PI);
        g.fillStyle = color;
        g.fill();
      };
      shadow(g, 10, 2, 36, 8);
      [
        [-20, -2],
        [20, -2],
        [-10, 4],
        [10, 4],
      ].forEach(
        ([foot, y], i) => // prettier-ignore
        line(g, [[foot, y], [foot * 0.82, -62]], i < 2 ? "#7f98a4" : "#a9bfc9", 3.4), // prettier-ignore
      );
      line(g, [[-18, -26], [18, -40], [-18, -40], [18, -26]], "#8fa6b1", 1.4); // prettier-ignore
      tank(base - high, base, "#ffffff", "#a8c2cf");
      const water = base - high * 0.86 * level;
      tank(water, base, "#4cc3ee", "#0b6f94");
      oval(g, 0, water, radius, 7);
      g.fillStyle = "#8fe0fa";
      g.fill();
      g.beginPath();
      g.moveTo(-radius - 3, base - high);
      g.quadraticCurveTo(0, base - high - 24, radius + 3, base - high);
      g.ellipse(0, base - high, radius + 3, 8, 0, 0, Math.PI);
      g.fillStyle = ORANGE;
      g.fill();
    });

  /* --- The scene, for one size of the window --------------------- */
  let scene = null;
  let paintings = 0;

  const isDark = () => document.documentElement.dataset.theme === "dark";

  const measureScene = () => {
    const box = canvas.getBoundingClientRect();
    const [width, height] = [box.width, box.height];
    const places = steps.map((step) => {
      const { left, width: wide } = step.getBoundingClientRect();
      return left + wide / 2 - box.left;
    });
    const small = phone.matches;
    const scale = clamp(width / 1500, 0.46, 0.88);
    const path = steps[0].getBoundingClientRect().top - box.top;
    const deep = small ? 140 : 190;
    const level = path - (small ? 124 : 160);
    const middle = places[2];
    const unit = deep * 1.82;
    const surface = (x) =>
      level +
      16 * scale * Math.sin((x / width) * 5.2 + 0.4) -
      30 * scale * (x / width) +
      10 * scale * Math.sin((x / width) * 13);
    const along = (x) => (x - middle) / unit;
    const cell = places[1] - places[0];
    const cut = [places[1] - cell * 0.46, places[1] + cell * 0.46];
    const ground = buildGround(
      [places[1] + cell * 0.18, places[3], places[4]].map(along),
      along(places[1] - cell * 0.22),
    );
    return {
      ...{ width, height, places, small, scale, deep, level, middle, unit },
      ...{ surface, along, cell, cut, ground },
      below: (x, d) => surface(x) + d * deep,
      dots: Math.min(2, devicePixelRatio || 1),
      dark: isDark(),
      // The ground is painted once, then only moved.
      rock: null,
    };
  };

  /** Paint the ground in short parts, so that the page never waits. */
  const paintGround = async (scene) => {
    const mine = ++paintings;
    const { width, height, level, deep, along, ground } = scene;
    const depth = (height - level + 60) / deep;
    const picture = sheet(width, depth * deep);
    const pen = picture.getContext("2d");
    let pause = performance.now();
    for (let x = 0; x < picture.width; x += 4) {
      const strip = pen.createImageData(4, picture.height);
      for (let j = 0, p = 0; j < picture.height; j++)
        for (let i = 0; i < 4; i++, p += 4) {
          strip.data.set(ground.groundColor(along(x + i), j / deep), p);
          strip.data[p + 3] = 255;
        }
      pen.putImageData(strip, x, 0);
      if (performance.now() - pause > 8) {
        await new Promise((next) => setTimeout(next));
        if (mine !== paintings) return;
        pause = performance.now();
      }
    }
    scene.rock = picture;
    scene.back = paintBack(scene);
    draw();
  };

  /** Return the image that an inversion of the window gives. */
  const paintSection = ({ cut, along, ground }) => {
    const [columns, rows] = [40, 24];
    const values = [];
    for (let j = 0; j < rows; j++)
      for (let i = 0; i < columns; i++) {
        // Less detail with depth, as in a real section.
        const d = (j + 0.5) / rows;
        const blur = 0.02 + 0.075 * d;
        const s = along(mix(...cut, (i + 0.5) / columns));
        let [sum, weights] = [0, 0];
        for (let q = -2; q <= 2; q++)
          for (let p = -2; p <= 2; p++) {
            const weight = Math.exp(-(p * p + q * q) / 3);
            const depth = clamp(d + q * blur * 0.6, 0.01, 0.99);
            sum += weight * ground.resistivity(s + p * blur * 0.45, depth);
            weights += weight;
          }
        values.push(sum / weights);
      }
    const picture = sheet(columns * 6, rows * 6);
    const pen = picture.getContext("2d");
    const image = pen.createImageData(picture.width, picture.height);
    for (let y = 0, p = 0; y < picture.height; y++)
      for (let x = 0; x < picture.width; x++, p += 4) {
        const u = clamp(x / 6 - 0.5, 0, columns - 1.001);
        const v = clamp(y / 6 - 0.5, 0, rows - 1.001);
        const at = Math.floor(v) * columns + Math.floor(u);
        const value = mix(
          mix(values[at], values[at + 1], u % 1),
          mix(values[at + columns], values[at + columns + 1], u % 1),
          v % 1,
        );
        image.data.set(sectionColor(value), p);
        image.data[p + 3] = 255;
      }
    pen.putImageData(image, 0, 0);
    return picture;
  };

  /** Draw a flat picture under the surface, from x0 to x1. */
  const follow = (g, { surface }, picture, x0, x1, height) => {
    const part = picture.width / (x1 - x0);
    for (let x = x0; x < x1; x += 4) {
      const wide = Math.min(6, x1 - x);
      const from = (x - x0) * part;
      g.drawImage(
        picture,
        ...[from, 0, Math.min(wide * part, picture.width - from)],
        ...[picture.height, x, surface(x), wide, height],
      );
    }
  };

  /** Give a section the shape of the surface, in a picture of its own. */
  const bend = (section) => {
    const { dots, cut, width, height, deep } = scene;
    const picture = sheet(width * dots, height * dots);
    const g = picture.getContext("2d");
    g.scale(dots, dots);
    follow(g, scene, section, ...cut, deep * 0.72);
    return picture;
  };

  /** Draw all that never moves: the sky, the hills, the ground. */
  const paintBack = (scene) => {
    const { width, height, scale, small, surface, places, dark } = scene;
    const { dots, level, deep, ground, along } = scene;
    const picture = sheet(width * dots, height * dots);
    const g = picture.getContext("2d");
    g.scale(dots, dots);
    g.lineCap = g.lineJoin = "round";

    // The sun, or the moon with its stars.
    const [sunX, sunY] = small
      ? [width * 0.56, level - 88]
      : [width * 0.93, Math.max(120, level * 0.42)];
    const glow = g.createRadialGradient(
      ...[sunX, sunY, 0, sunX, sunY, 170 * scale],
    );
    glow.addColorStop(0, dark ? "rgb(200 232 246 / .35)" : "rgb(255 214 140 / .75)"); // prettier-ignore
    glow.addColorStop(1, dark ? "rgb(200 232 246 / 0)" : "rgb(255 214 140 / 0)"); // prettier-ignore
    g.fillStyle = glow;
    g.fillRect(0, 0, width, level);
    disc(g, sunX, sunY, 34 * scale, dark ? "#eaf5fa" : "#ffc868");
    if (dark)
      for (let i = 0; i < 90; i++) {
        const [x, y] = [chance(i, 3) * width, chance(i, 8) * level * 0.8];
        // None behind the words.
        const beside = Math.abs(x - width / 2) > (small ? width : 500);
        if (beside || y > level - 130)
          disc(g, x, y, 0.5 + chance(i, 5), "rgb(255 255 255 / 0.7)");
      }
    else
      for (const [x, y, size] of [
        [0.08, 0.32, 1],
        [0.14, 0.66, 0.6],
      ])
        place(g, x * width, y * level, small ? 0 : size, () => {
          bar(g, -52, -14, 104, 28, "#fbfeff");
          disc(g, -40, 0, 14, "#fbfeff");
          disc(g, 40, 0, 14, "#fbfeff");
          disc(g, -14, -14, 20, "#fbfeff");
          disc(g, 16, -18, 26, "#fbfeff");
        });

    // Domes of granite, far away, then nearer and nearer.
    const hills = (color, base, bumps, domes) => {
      const points = [[0, height]];
      for (let i = 0; i <= 200; i++) {
        const x = (i / 200) * width;
        let y = surface(x) - base * scale;
        for (const [middle, half, high] of domes) {
          const part = 1 - ((x / width - middle) / half) ** 2;
          if (part > 0) y -= high * scale * Math.sqrt(part);
        }
        points.push([x, y + bumps * (noise(i * 0.24, base) - 0.5)]);
      }
      area(g, [...points, [width, height]], color);
    };
    hills(dark ? "#123f57" : "#c3e1ea", 34, 10, [
      ...[[0.55, 0.05, 60], [0.6, 0.07, 92], [0.97, 0.09, 70], [0.08, 0.08, 30]], // prettier-ignore
    ]);
    hills(dark ? "#0f4a55" : "#9fd0c9", 18, 12, [
      ...[[0.71, 0.09, 52], [0.44, 0.06, 26], [0.9, 0.06, 20]], // prettier-ignore
    ]);
    hills(dark ? "#1c5a4a" : "#8fc48a", 7, 9, []);
    for (let i = 0; i < 34; i++) {
      const x = chance(i, 21) * width;
      const size = (0.34 + 0.2 * chance(i, 4)) * scale;
      drawTree(g, x, surface(x) - 7 * scale, size, i % 2);
    }

    // The ground: flat colors first, then the painted one.
    const under = (d) => {
      const points = [[0, height]];
      for (let x = 0; x <= width + 8; x += 8)
        points.push([x, scene.below(x, typeof d === "number" ? d : d(x))]);
      return [...points, [width + 8, height]];
    };
    area(g, under(0), "#a7532f");
    area(g, under(0.095), "#cfa877");
    area(
      g,
      under((x) => ground.rock(along(x))),
      "#566a77",
    );
    if (scene.rock) follow(g, scene, scene.rock, 0, width, scene.rock.height);
    const night = g.createLinearGradient(0, level, 0, level + deep * 2.4);
    night.addColorStop(0, dark ? "rgb(4 32 47 / .34)" : "rgb(4 32 47 / 0)"); // prettier-ignore
    night.addColorStop(0.5, dark ? "rgb(4 32 47 / .5)" : "rgb(4 32 47 / .4)");
    night.addColorStop(1, dark ? "rgb(4 32 47 / .74)" : "rgb(4 32 47 / .56)");
    area(g, under(0), night);
    const grass = [];
    for (let x = 0; x <= width + 6; x += 6) grass.push([x, surface(x)]);
    line(g, grass, dark ? "#3d7a4e" : "#6fae5a", 7 * scale);

    // Trees and houses, between the places.
    const between = (i, part) => mix(places[i], places[i + 1], part);
    if (!small) {
      const [first, second] = [between(3, 1.42), between(3, 1.62)];
      drawHouse(g, first, surface(first) + 1, 1.6 * scale, "#f3dfc1", "#c65f33"); // prettier-ignore
      drawHouse(g, second, surface(second) + 1, 1.35 * scale, "#fff", "#8fb0bf"); // prettier-ignore
    }
    [
      [between(0, -0.42), 1.43],
      [between(0, 0.52), 1.05],
      [between(1, 0.5), 1.37],
      [between(2, 0.52), 1.15],
      [between(3, 0.6), 0.88],
    ].forEach(([x, size], i) =>
      drawTree(g, x, surface(x) + 1, size * scale, i % 2),
    );
    return picture;
  };

  /* --- What moves ------------------------------------------------ */
  let current = 0;
  let clock = 0;
  const light = steps.map((_, i) => (i ? 0 : 1)); // How lit is a place.
  const since = steps.map(() => (calm ? END : 0)); // Its own clock.

  const drawMeasure = (g) => {
    const { places, cell, surface, deep, scale, dark } = scene;
    const [middle, half, on] = [places[0], cell * 0.4, light[0]];
    const step = half / 4;
    const reach = (Math.floor(since[0] * 2) % 3) + 2;
    g.globalAlpha = Math.max(0.45, on);
    // The current, between the two orange electrodes.
    g.setLineDash([9, 7]);
    g.lineDashOffset = -clock * 40 * on;
    for (let k = 1; k <= 4; k++) {
      const path = [];
      for (let j = 0; j <= 30; j++) {
        const angle = (Math.PI * j) / 30;
        const x = middle - reach * step * Math.cos(angle);
        const d = 0.6 * (reach / 4) * (k / 4) * Math.sin(angle);
        path.push([x, surface(x) + deep * d]);
      }
      line(g, path, `rgb(255 236 200 / ${1 - 0.15 * k})`, 2.6);
    }
    g.setLineDash([]);
    const cable = [];
    for (let i = -10; i <= 10; i++) {
      const x = middle + (half * i) / 10;
      cable.push([x, surface(x) - 5 * scale]);
    }
    line(g, cable, ORANGE, 2.4);
    for (let i = -4; i <= 4; i++) {
      const x = middle + i * step;
      const y = surface(x);
      const sends = Math.abs(i) === reach;
      const color = sends ? ORANGE : dark ? "#eaf5fa" : "#0a3148";
      const top = y - (sends ? 20 : 12) * scale;
      line(g, [[x, y + 8 * scale], [x, top]], color, sends ? 4 : 2.4); // prettier-ignore
      if (sends) disc(g, x, top, 5 * scale, ORANGE);
    }
    drawPerson(g, middle + 3, surface(middle + 3), 1.25 * scale);
    g.globalAlpha = 1;
  };

  const drawImage = (g) => {
    const { cut, below } = scene;
    const [left, right] = cut;
    const shown = current === 1 ? ease(since[1] / 1.4) : 1;
    g.save();
    g.beginPath();
    g.rect(left, 0, (right - left) * shown, scene.height);
    g.clip();
    g.globalAlpha = mix(0.62, 1, light[1]);
    g.drawImage(scene.section, 0, 0, scene.width, scene.height);
    g.restore();
    const frame = [];
    for (let i = 0; i <= 20; i++) frame.push(mix(left, right, i / 20));
    const top = frame.map((x) => [x, below(x, 0)]);
    const bottom = frame.map((x) => [x, below(x, 0.72)]).reverse();
    const color = `rgb(255 255 255 / ${mix(0.6, 1, light[1])})`;
    line(g, [...top, ...bottom, top[0]], color, 2.4);
  };

  const drawPredict = (g) => {
    const { places, cell, surface, below, deep, scale } = scene;
    const seen = mix(0.55, 1, light[2]);
    const sites = [
      [-0.31, 0.34, "3"],
      [-0.02, 0.58, "2"],
      [0.28, 0.93, "1"],
    ];
    sites.forEach(([part, value, label], i) => {
      const best = label === "1";
      const x = places[2] + part * cell;
      const grown = current === 2 ? ease((since[2] - 0.25 * i) / 0.7) : 1;
      const [half, foot, full] = [cell * 0.095, below(x, 0.7), deep * 0.55];
      const top = foot - full * value * grown;
      g.globalAlpha = seen * 0.35;
      bar(g, x - half, foot - full, 2 * half, full, NIGHT);
      g.globalAlpha = seen;
      bar(g, x - half, top, 2 * half, foot - top, best ? ORANGE : "#4cc3ee");
      // The interval of the prediction.
      const [wide, high] = [6 * scale, 12 * scale];
      line(g, [[x, top - high], [x, top + high]], "#fff", 2.4); // prettier-ignore
      for (const y of [top - high, top + high])
        line(g, [[x - wide, y], [x + wide, y]], "#fff", 2.4); // prettier-ignore
      if (best && light[2] > 0.1) {
        const wave = (clock * 0.6) % 1;
        g.globalAlpha = light[2] * (1 - wave);
        oval(g, x, surface(x), 10 + 30 * wave, 4 + 10 * wave);
        g.strokeStyle = "#fff";
        g.lineWidth = 2.6;
        g.stroke();
        g.globalAlpha = seen;
      }
      const size = (best ? 1.35 : 1.02) * Math.max(0.55, scale);
      drawPin(g, x, surface(x) - 20 * (1 - grown), size, label, best);
    });
    g.globalAlpha = 1;
  };

  const drawBorehole = (g, x, deepest, water) => {
    const { surface, below, along, ground, deep, scale } = scene;
    const half = 6 * Math.max(0.7, scale);
    g.fillStyle = NIGHT;
    g.fillRect(x - half, surface(x), 2 * half, deepest * deep);
    if (water < deepest) {
      g.fillStyle = "#38b9e8";
      const top = below(x, water);
      g.fillRect(x - half + 2, top, 2 * half - 4, (deepest - water) * deep);
    }
    // The casing stops in the hard rock.
    const casing = below(x, Math.min(deepest, ground.rock(along(x))));
    for (const side of [x - half, x + half])
      line(g, [[side, surface(x)], [side, casing]], "#eaf5fa", 2); // prettier-ignore
  };

  const drawDrill = (g) => {
    const { places, surface, below, scale } = scene;
    const x = places[3];
    const time = since[3];
    const drilling = current === 3;
    const depth = drilling ? 0.04 + 0.7 * ease(time / 2.8) : 0.6;
    const rises = drilling && time > 2.8;
    const water = rises ? mix(0.74, 0.2, ease((time - 2.8) / 1.2)) : 1;
    g.globalAlpha = mix(0.8, 1, light[3]);
    drawBorehole(g, x, depth, water);
    const bit = below(x, depth);
    const size = 8 * scale;
    area(g, [[x - size, bit - size], [x + size, bit - size], [x, bit + size]], ORANGE); // prettier-ignore
    drawRig(g, x, surface(x) + 2, 1.12 * scale, depth);
    g.globalAlpha = light[3];
    g.font = `700 ${Math.max(12, 15 * scale)}px Inter, system-ui, sans-serif`;
    g.textAlign = "left";
    g.textBaseline = "middle";
    g.strokeStyle = "rgb(4 32 47 / 0.85)";
    g.lineWidth = 5;
    for (const d of [0.25, 0.5, 0.73]) {
      if (depth < d) continue;
      const words = `${Math.round((d * FULL) / 10) * 10} m`;
      g.strokeText(words, x + 14 * scale, below(x, d));
      g.fillStyle = "#fff";
      g.fillText(words, x + 14 * scale, below(x, d));
    }
    g.globalAlpha = 1;
  };

  // The water table, with the cone of the pump.
  const waterTable = (x) => {
    const pumped = 0.35 + 0.65 * light[4] * ease(since[4] / 2);
    const away = Math.abs(x - scene.places[4]) / (scene.cell * 0.2);
    return 0.18 + 0.22 * pumped * Math.exp(-away);
  };

  const drawWater = (g) => {
    const { width, ground, along, below } = scene;
    const [top, bottom] = [[], []];
    for (let x = 0; x <= width + 6; x += 6) {
      const base = ground.rock(along(x));
      top.push([x, below(x, Math.min(waterTable(x), base))]);
      bottom.push([x, below(x, base)]);
    }
    area(g, [...top, ...bottom.reverse()], "rgb(27 159 212 / 0.26)");
    line(g, top, "#d7f5ff", 1.6);
  };

  const drawPump = (g) => {
    const { places, cell, surface, below, along, ground, scale } = scene;
    const { middle, unit, small } = scene;
    const [x, on] = [places[4], light[4]];
    drawBorehole(g, x, 0.74, waterTable(x));
    // Drops come along the fracture, from both sides.
    g.globalAlpha = Math.max(0.15, on);
    for (let i = 0; i < 22; i++) {
      const near = (clock * 0.4 + i / 22) % 1;
      const d = 0.55 + (1 - near) * (i % 2 ? 0.35 : -0.18);
      const at = middle + ground.along(along(x), d) * unit;
      const size = (1.5 + 1.8 * near) * Math.max(0.7, scale);
      disc(g, at + 3 * Math.sin(i * 7), below(at, d), size, "#c8f3ff");
    }
    g.globalAlpha = 1;
    const tower = x + cell * (small ? 0.22 : 0.3);
    const pipe = [x, tower].map((q) => [q, surface(q) - 6 * scale]);
    line(g, pipe, "#04506e", 5 * scale);
    line(g, pipe, "#5fcdf2", 2.6 * scale);
    g.globalAlpha = on;
    for (let i = 0; i < 4; i++) {
      const part = (clock * 0.6 + i / 4) % 1;
      const [from, to] = pipe;
      const drop = [mix(from[0], to[0], part), mix(from[1], to[1], part)];
      disc(g, ...drop, 2.6 * scale, "#fff");
    }
    g.globalAlpha = 1;
    const level = current === 4 ? 0.2 + 0.72 * clamp(since[4] / 3.4) : 0.3;
    drawTower(g, tower, surface(tower), 1.2 * scale, level);
    place(g, x, surface(x), scale, () => {
      g.fillStyle = WATER;
      g.fillRect(-10, -22, 20, 24);
      g.fillStyle = ORANGE;
      g.fillRect(-13, -27, 26, 6);
    });
  };

  /** Leave the light on one place, and a veil on the others. */
  const drawVeil = (g) => {
    const { width, height, places, cell, surface, dark } = scene;
    const total = light.reduce((sum, v) => sum + v, 0);
    const x = light.reduce((sum, v, i) => sum + v * places[i], 0) / total;
    const color = (part) => `rgb(4 32 47 / ${part})`;
    const full = dark ? 0.56 : 0.36;
    const veil = g.createLinearGradient(x - width, 0, x + width, 0);
    const stop = (away, part) =>
      veil.addColorStop(clamp(0.5 + (away * cell) / (2 * width)), color(part));
    stop(-0.64, full);
    stop(-0.46, 0);
    stop(0.46, 0);
    stop(0.64, full);
    const ground = [[0, height]];
    for (let q = 0; q <= width + 6; q += 6) ground.push([q, surface(q) + 1]);
    area(g, [...ground, [width + 6, height]], veil);
  };

  const draw = () => {
    if (!scene) return;
    ctx.setTransform(scene.dots, 0, 0, scene.dots, 0, 0);
    ctx.clearRect(0, 0, scene.width, scene.height);
    ctx.lineCap = ctx.lineJoin = "round";
    ctx.drawImage(scene.back, 0, 0, scene.width, scene.height);
    drawWater(ctx);
    drawMeasure(ctx);
    drawImage(ctx);
    drawPredict(ctx);
    drawDrill(ctx);
    drawPump(ctx);
    drawVeil(ctx);
  };

  /* --- The size and the theme ------------------------------------ */
  const build = () => {
    const before = scene;
    scene = measureScene();
    if (!scene.width || !scene.height) {
      scene = null;
      return;
    }
    canvas.width = scene.width * scene.dots;
    canvas.height = scene.height * scene.dots;
    scene.section = bend(paintSection(scene));
    // The old ground stays, a little stretched, until the new one.
    scene.rock = before?.rock ?? null;
    scene.back = paintBack(scene);
    draw();
    paintGround(scene);
  };
  let waiting = 0;
  let size = "";
  new ResizeObserver(() => {
    const now = [hero.clientWidth, canvas.clientHeight].join();
    if (now === size) return;
    size = now;
    clearTimeout(waiting);
    waiting = setTimeout(build, scene ? 150 : 0);
  }).observe(hero);
  new MutationObserver(() => {
    if (!scene || scene.dark === isDark()) return;
    scene.dark = isDark();
    scene.back = paintBack(scene);
    draw();
  }).observe(document.documentElement, { attributeFilter: ["data-theme"] });

  /* --- The steps ------------------------------------------------- */
  let held = false; // A step is under the mouse.
  let stopped = calm;
  let visible = true;
  const choose = (chosen) => {
    if (chosen !== current) since[chosen] = calm ? END : 0;
    current = chosen;
    steps.forEach((step, i) => step.classList.toggle("is-lit", i === chosen));
    if (stopped) {
      // Without motion, the place is shown complete.
      light.fill(0);
      light[chosen] = 1;
      since[chosen] = END;
      draw();
    }
  };
  steps.forEach((step, i) => {
    const hold = () => {
      held = true;
      choose(i);
    };
    const leave = () => {
      held = false;
    };
    step.addEventListener("mouseenter", hold);
    step.addEventListener("focus", hold);
    step.addEventListener("mouseleave", leave);
    step.addEventListener("blur", leave);
  });
  choose(0);

  if (calm) return;
  let last = 0;
  let asked = 0;
  const move = (now) => {
    asked = requestAnimationFrame(move);
    // Thirty pictures a second are enough.
    if (now - last < 30) return;
    const passed = Math.min(0.1, (now - last) / 1000);
    last = now;
    clock += passed;
    light.forEach((v, i) => {
      light[i] = mix(v, i === current ? 1 : 0, 1 - Math.exp(-6 * passed));
      since[i] += passed;
    });
    if (!held && since[current] > TURN) {
      const next = (current + 1) % steps.length;
      // One round is enough. Then the landscape stays still.
      if (next === 0) stopped = true;
      choose(next);
      if (stopped) return update();
    }
    draw();
  };
  const update = () => {
    cancelAnimationFrame(asked);
    if (!stopped && visible) asked = requestAnimationFrame(move);
    still.textContent = stopped ? "Play" : "Pause";
  };
  still.hidden = false;
  still.addEventListener("click", () => {
    stopped = !stopped;
    update();
  });
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    update();
  }).observe(hero);
}
