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
