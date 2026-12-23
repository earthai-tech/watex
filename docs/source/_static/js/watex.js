/* Close a long script from its end, without scrolling back up. */
document.querySelectorAll("details.wx-code").forEach((panel) => {
  const lines = panel.querySelector("pre").textContent.split("\n").length;
  if (lines < 25) return;
  const button = document.createElement("button");
  button.type = "button";
  button.className = "btn btn-sm m-2";
  button.textContent = "Close the script";
  button.addEventListener("click", () => {
    panel.open = false;
    panel.scrollIntoView({ block: "center" });
    panel.querySelector("summary").focus({ preventScroll: true });
  });
  panel.append(button);
});

/* Buttons that copy a command or a reference. */
document.querySelectorAll("button[data-copy]").forEach((button) => {
  if (!navigator.clipboard) return;
  const label = button.textContent;
  button.hidden = false;
  button.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(button.dataset.copy);
      button.textContent = "Copied";
    } catch {
      button.textContent = "Not copied";
    }
    setTimeout(() => (button.textContent = label), 1800);
  });
});

/* The badges at the top of the changelog choose the entries. */
const legend = document.querySelector(".wx-legend");
if (legend) {
  const entries = [...document.querySelectorAll(".bd-article li")].filter(
    (item) =>
      !legend.contains(item) &&
      item.querySelector(":scope > p > .wx-badge:first-child"),
  );
  const lists = new Set(entries.map((item) => item.parentElement));
  const buttons = [...legend.querySelectorAll(".wx-badge")].map((badge) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = badge.className;
    button.textContent = badge.textContent;
    button.setAttribute("aria-pressed", "false");
    badge.replaceWith(button);
    return button;
  });
  const choose = () => {
    const chosen = buttons
      .filter((button) => button.getAttribute("aria-pressed") === "true")
      .map((button) => button.textContent);
    entries.forEach((item) => {
      const names = [...item.querySelectorAll(".wx-badge")].map(
        (badge) => badge.textContent,
      );
      item.hidden =
        chosen.length > 0 && !names.some((name) => chosen.includes(name));
    });
    // A title without any entry left goes too.
    lists.forEach((list) => {
      const empty = [...list.children].every((item) => item.hidden);
      list.hidden = empty;
      const title = list.previousElementSibling;
      if (title?.classList.contains("rubric")) title.hidden = empty;
      const section = list.closest("section");
      section.hidden = [...section.querySelectorAll("li")].every(
        (item) => item.hidden,
      );
    });
  };
  buttons.forEach((button) =>
    button.addEventListener("click", () => {
      const pressed = button.getAttribute("aria-pressed") === "true";
      button.setAttribute("aria-pressed", String(!pressed));
      choose();
    }),
  );
}

/* The picture of the home page stops on demand, and out of sight. */
const hero = document.querySelector(".wx-hero");
if (hero && matchMedia("(prefers-reduced-motion: no-preference)").matches) {
  const still = hero.querySelector(".wx-still");
  let stopped = false;
  let visible = true;
  const update = () => {
    hero.classList.toggle("is-still", stopped || !visible);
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

/* The steps of the home page. An animation of CSS starts again each
 * time its scene is shown, and the progress bar is the clock. */
const story = document.querySelector(".wx-story");
if (story) {
  const steps = [...story.querySelectorAll(".wx-step")];
  const scenes = steps.map((step) =>
    document.getElementById(step.getAttribute("aria-controls")),
  );
  const pause = story.querySelector(".wx-pause");

  let current = 0;
  const show = (chosen) => {
    current = chosen;
    steps.forEach((step, i) => {
      step.setAttribute("aria-selected", i === chosen);
      step.tabIndex = i === chosen ? 0 : -1;
      scenes[i].hidden = i !== chosen;
    });
  };
  const play = (on) => {
    story.classList.toggle("is-playing", on);
    pause.textContent = on ? "Pause" : "Play";
  };

  steps.forEach((step, i) => {
    step.addEventListener("click", () => {
      touched = true;
      play(false);
      show(i);
    });
    step.addEventListener("keydown", (event) => {
      const move = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 };
      if (!(event.key in move)) return;
      event.preventDefault();
      const next = (i + move[event.key] + steps.length) % steps.length;
      play(false);
      show(next);
      steps[next].focus();
    });
    step.querySelector(".wx-progress").addEventListener("animationend", () =>
      show((i + 1) % steps.length),
    );
  });
  pause.addEventListener("click", () =>
    play(!story.classList.contains("is-playing")),
  );

  // Start when the reader arrives, and wait when they leave.
  let seen = false;
  let touched = false;
  new IntersectionObserver(
    ([entry]) => {
      story.classList.toggle("is-away", !entry.isIntersecting);
      if (!entry.isIntersecting || seen) return;
      seen = true;
      show(current);
      story.classList.add("is-ready");
      if (matchMedia("(prefers-reduced-motion: no-preference)").matches) {
        pause.hidden = false;
        play(!touched);
      }
    },
    { threshold: 0.3 },
  ).observe(story);
  show(0);
}

/* A plot of the gallery moves when the reader asks, one at a time. */
if (matchMedia("(prefers-reduced-motion: no-preference)").matches) {
  const shows = [...document.querySelectorAll(".wx-show")];
  const names = { true: "Stop", false: "Play" };
  const play = (chosen) =>
    shows.forEach((show) => {
      const on = show === chosen;
      show.classList.toggle("is-ready", on);
      const name = show.querySelector("h3").textContent;
      show
        .querySelector(".wx-play")
        .setAttribute("aria-label", `${names[on]}: ${name}`);
    });
  shows.forEach((show) => {
    const button = show.querySelector(".wx-play");
    button.hidden = false;
    button.addEventListener("click", () => {
      if (show.classList.contains("is-ready")) return play(null);
      play(show);
      Promise.all(
        show.getAnimations({ subtree: true }).map((move) => move.finished),
      ).then(
        () => show.classList.contains("is-ready") && play(null),
        () => {}, // Stopped before its end.
      );
    });
  });
}
