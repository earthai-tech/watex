/* The cards of the examples: the pictures move in the card under the
 * mouse, and in no other. Then a search box and buttons that keep only
 * some cards. Without this script, the pictures move with a finger or
 * a wheel, and all the cards are there. */
const still = matchMedia("(prefers-reduced-motion: reduce)");
const PAUSE = 2200; // Milliseconds for each picture.

document.querySelectorAll(".wx-example").forEach((card) => {
  const reel = card.querySelector(".wx-reel");
  const track = reel.querySelector(".wx-reel-track");
  const total = track.children.length;
  if (total < 2) {
    track.removeAttribute("tabindex");
    return;
  }

  const count = document.createElement("span");
  count.className = "wx-reel-count";
  count.setAttribute("aria-hidden", "true");
  const place = () => Math.round(track.scrollLeft / track.clientWidth);
  const go = (number) =>
    track.scrollTo({
      left: number * track.clientWidth,
      behavior: still.matches ? "instant" : "smooth",
    });

  let clock = 0;
  const stop = () => clearInterval(clock);
  // With the keyboard, the arrows move the track itself.
  const buttons = [-1, 1].map((side) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "wx-reel-move";
    button.dataset.side = side;
    button.tabIndex = -1;
    button.ariaLabel = side < 0 ? "Picture before" : "Next picture";
    const icon = side < 0 ? "left" : "right";
    button.innerHTML = `<i class="fa-solid fa-chevron-${icon}"></i>`;
    button.addEventListener("click", () => {
      stop();
      go(place() + side);
    });
    return button;
  });
  const mark = () => {
    const now = place();
    count.textContent = `${now + 1} / ${total}`;
    buttons[0].disabled = now === 0;
    buttons[1].disabled = now === total - 1;
  };
  track.addEventListener("scroll", mark, { passive: true });
  reel.append(count, ...buttons);
  reel.classList.add("is-ready");
  mark();

  card.addEventListener("pointerenter", (event) => {
    if (event.pointerType !== "mouse" || still.matches) return;
    stop();
    clock = setInterval(() => go((place() + 1) % total), PAUSE);
  });
  card.addEventListener("pointerleave", stop);
  // The reader has taken the control.
  track.addEventListener("wheel", stop, { passive: true });
  track.addEventListener("keydown", stop);
});

const grids = [...document.querySelectorAll(".wx-examples")];
const simplify = (text) =>
  text
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase();
const cards = grids.flatMap((grid) => {
  const { family } = grid.dataset;
  const title = grid.closest("section").firstElementChild.textContent;
  return [...grid.children].map((card) => {
    const words = [title, card.textContent];
    card
      .querySelectorAll("img")
      .forEach((picture) => words.push(picture.alt));
    return { card, family, text: simplify(words.join(" ")) };
  });
});

const box = document.createElement("form");
box.className = "wx-api-search wx-example-search";
box.setAttribute("role", "search");
box.innerHTML = `
  <i class="fa-solid fa-magnifying-glass" aria-hidden="true"></i>
  <input type="search" autocomplete="off" spellcheck="false"
    aria-label="Search the examples"
    placeholder="Search a method, a place or a question">
  <p role="status"></p>`;
const input = box.querySelector("input");
const status = box.querySelector("p");
const families = document.createElement("div");
families.className = "wx-families";
const none = document.createElement("p");
none.textContent = "No example has these words.";
none.hidden = true;

let chosen = "";
const filter = () => {
  const words = simplify(input.value).split(/\s+/).filter(Boolean);
  let left = 0;
  cards.forEach(({ card, family, text }) => {
    card.hidden =
      (chosen && family !== chosen) ||
      !words.every((word) => text.includes(word));
    left += !card.hidden;
  });
  // A title without any card goes too.
  document.querySelectorAll(".bd-article section section").forEach(
    (section) => {
      section.hidden = !section.querySelector(
        ".wx-example:not([hidden])",
      );
    },
  );
  status.textContent =
    left === cards.length
      ? `${left} examples`
      : `${left} of ${cards.length} examples`;
  none.hidden = left > 0;
};
["", ...new Set(cards.map(({ family }) => family))].forEach((family) => {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = family || "All";
  button.setAttribute("aria-pressed", family === "");
  button.addEventListener("click", () => {
    chosen = family;
    [...families.children].forEach((other) =>
      other.setAttribute("aria-pressed", other === button),
    );
    filter();
  });
  families.append(button);
});
box.addEventListener("submit", (event) => event.preventDefault());
input.addEventListener("input", filter);
document
  .querySelector(".wx-examples")
  .closest("section")
  .before(box, families, none);
filter(); // The browser may keep the words after "Back".
