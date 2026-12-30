/* The FAQ: the reader types a question with their own words, in English
   or in French, and the best answers come first. The address keeps the
   search (?q=rms&for=sbc), and each question has its own address.
   Without JavaScript, the page is the complete list. */
import { focusWithSlash, mark, pattern, plain } from "./watex-search.js";

// Words of any question. They say nothing about its subject.
const EMPTY = new Set(
  `a about am an and any are as at be been but by can could do does did
  for from get give go had has have how i if in into is it its make me
  my need no not of on or our please should so some that the their them
  there these they this to too us use using want was we what when where
  which who why will with would you your
  au aux avec ce ces cette comment dans de des du elle en est et faire
  il je la le les leur ma mes mon ne nous ou par pas peut plus pour
  pourquoi puis quand que quel quelle quels qui quoi sa se ses son sont
  sur un une veux vous y`.split(/\s+/),
);

const make = (tag, className, text = "") => {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = text;
  return node;
};
const title = document.querySelector(".bd-article h1");
const panels = [...document.querySelectorAll("details.wx-question")];
const groups = [...new Set(panels.map((panel) => panel.closest("section")))];

const items = panels.map((panel) => {
  const summary = panel.querySelector("summary > span").textContent;
  return {
    panel,
    group: panel.closest("section"),
    program: panel.dataset.for,
    title: plain(summary),
    usual: plain(panel.dataset.words),
    text: plain(
      `${panel.querySelector(".wx-answer").textContent} ${panel.dataset.for}`,
    ),
  };
});
const known = new Set(
  items
    .flatMap((item) => [item.title, item.usual, item.text])
    .join(" ")
    .split(/[^a-z0-9]+/)
    .filter((word) => word.length > 3),
);

/* --- The field, and the buttons of the two programs ------------- */
const box = make("form", "wx-api-search wx-faq-search");
box.setAttribute("role", "search");
box.innerHTML = `
  <i class="fa-solid fa-magnifying-glass" aria-hidden="true"></i>
  <input type="search" autocomplete="off" spellcheck="false"
    aria-label="Search the questions"
    placeholder="Ask with your own words: key for a student, RMS too high...">
  <kbd aria-hidden="true">/</kbd>`;
const input = box.querySelector("input");
const bar = make("div", "wx-families wx-programs");
const buttons = [
  ["", "All"],
  ["watex", "WATex"],
  ["sbc", "SBC"],
].map(([program, name]) => {
  const button = make("button", "", name);
  button.type = "button";
  button.dataset.program = program;
  bar.append(button);
  return button;
});
const line = make("div", "wx-log-line");
const status = make("p", "");
status.setAttribute("role", "status");
const all = make("button", "");
all.type = "button";
line.append(status, all);
const found = make("div", "wx-faq-found");
const help = make("p", "wx-api-none", "Not the answer that you need? ");
const everywhere = make("a", "", "Search the whole documentation");
const ask = make("a", "", "ask your question on GitHub");
ask.href = "https://github.com/earthai-tech/watex/issues";
help.append(everywhere, " or ", ask, ".");
groups[0].before(box, bar, line, found, help);

/* --- Search ------------------------------------------------------ */
// One letter more, less, other, or two that changed places.
const isNear = (a, b) => {
  if (Math.abs(a.length - b.length) > 1) return false;
  let i = 0;
  while (i < a.length && a[i] === b[i]) i += 1;
  const [x, y] = [a.slice(i), b.slice(i)];
  return (
    x.slice(1) === y ||
    x === y.slice(1) ||
    x.slice(1) === y.slice(1) ||
    (x[0] === y[1] && x[1] === y[0] && x.slice(2) === y.slice(2))
  );
};
const hits = (item, word) =>
  (item.title.search(word) >= 0 && 5) ||
  (item.usual.search(word) >= 0 && 3) ||
  (item.text.search(word) >= 0 && 1) ||
  0;
const read = (text) => {
  const every = plain(text)
    .split(/[^a-z0-9./]+/)
    .map((word) => word.replace(/^[./]+|[./]+$/g, ""))
    .filter(Boolean);
  const useful = every.filter((word) => !EMPTY.has(word));
  return (useful.length ? useful : every).map((word) => {
    const same = pattern(word);
    if (word.length < 5 || items.some((item) => hits(item, same)))
      return same;
    const near = [...known].find((other) => isNear(word, other));
    return near ? pattern(near) : same;
  });
};

let program = "";
let shown = items;
const nameAll = () => {
  all.hidden = !shown.length;
  all.textContent = shown.every(({ panel }) => panel.open)
    ? "Close all"
    : "Open all";
};
const filter = () => {
  const patterns = read(input.value);
  const allowed = items.filter(
    (item) => !program || !item.program || item.program === program,
  );
  // The answers that have the most words of the question. Between
  // them, the title counts more than the text.
  const scores = new Map(
    allowed.map((item) => {
      const each = patterns.map((word) => hits(item, word));
      const count = each.filter(Boolean).length;
      return [item, [count, each.reduce((a, b) => a + b, 0)]];
    }),
  );
  const most = Math.max(0, ...[...scores.values()].map(([count]) => count));
  shown = patterns.length
    ? allowed
        .filter((item) => most && scores.get(item)[0] === most)
        .sort((a, b) => scores.get(b)[1] - scores.get(a)[1])
    : allowed;

  // Each question goes back to its group, in the first order.
  items.forEach(({ panel, group }) => group.append(panel));
  if (patterns.length) found.append(...shown.map(({ panel }) => panel));
  items.forEach((item) => {
    item.panel.hidden = !shown.includes(item);
  });
  groups.forEach((group) => {
    group.hidden =
      patterns.length > 0 || !shown.some((item) => item.group === group);
  });
  buttons.forEach((button) =>
    button.setAttribute("aria-pressed", button.dataset.program === program),
  );
  const count = `${shown.length} ${shown.length === 1 ? "question" : "questions"}`;
  const partly = most && most < patterns.length;
  status.textContent = !patterns.length
    ? count
    : shown.length
      ? `${count}${partly ? ", the closest to your words" : shown.length > 1 ? ", the best first" : ""}`
      : "No question has these words";
  help.hidden = !patterns.length;
  everywhere.href = `search.html?q=${encodeURIComponent(input.value)}`;
  nameAll();
  mark(
    patterns.length ? shown.map(({ panel }) => panel) : [],
    patterns,
  );
};

/* --- The address ------------------------------------------------- */
const write = () => {
  const asked = new URLSearchParams();
  if (input.value.trim()) asked.set("q", input.value.trim());
  if (program) asked.set("for", program);
  const query = asked.toString();
  history.replaceState(
    null,
    "",
    location.pathname + (query ? `?${query}` : ""),
  );
};
const change = () => {
  filter();
  write();
  // From far down the page, go back to the first answer.
  if (box.getBoundingClientRect().bottom > bar.getBoundingClientRect().top)
    title.closest("section").scrollIntoView({ behavior: "instant" });
};
const show = () => {
  const id = decodeURIComponent(location.hash.slice(1));
  const target = id ? document.getElementById(id) : null;
  if (!target) return;
  if (target.closest("[hidden]") || found.contains(target)) {
    input.value = "";
    program = "";
    filter();
    history.replaceState(null, "", `${location.pathname}#${id}`);
  }
  const panel = target.closest("details.wx-question");
  if (panel) panel.open = true;
  target.scrollIntoView({ behavior: "instant" });
};

items.forEach(({ panel }) => {
  panel.addEventListener("toggle", nameAll);
  if (!navigator.clipboard) return;
  const row = make("p", "wx-question-link");
  const copy = make("button", "", "Copy the link to this answer");
  copy.type = "button";
  copy.addEventListener("click", async () => {
    const address = `${location.origin}${location.pathname}#${panel.id}`;
    try {
      await navigator.clipboard.writeText(address);
      copy.textContent = "Copied";
    } catch {
      copy.textContent = address;
    }
    setTimeout(() => {
      copy.textContent = "Copy the link to this answer";
    }, 1800);
  });
  row.append(copy);
  panel.querySelector(".wx-answer").append(row);
});
input.addEventListener("input", change);
input.addEventListener("keydown", (event) => {
  if (event.key !== "Escape" || !input.value) return;
  event.preventDefault();
  input.value = "";
  change();
});
// Enter opens the best answer.
box.addEventListener("submit", (event) => {
  event.preventDefault();
  if (!input.value.trim()) return;
  if (!shown.length) location.href = everywhere.href;
  else shown[0].panel.open = true;
});
buttons.forEach((button) =>
  button.addEventListener("click", () => {
    program = button.dataset.program;
    change();
  }),
);
all.addEventListener("click", () => {
  const open = all.textContent === "Open all";
  shown.forEach(({ panel }) => {
    panel.open = open;
  });
});
focusWithSlash(input);
// A second click on the same link changes no address.
document.addEventListener("click", (event) => {
  const link = event.target.closest('a[href^="#"]');
  if (link?.hash === location.hash) show();
});
addEventListener("hashchange", show);
addEventListener("load", show);

const asked = new URLSearchParams(location.search);
input.value = asked.get("q") ?? "";
program = ["watex", "sbc"].includes(asked.get("for")) ? asked.get("for") : "";
filter();
show();
