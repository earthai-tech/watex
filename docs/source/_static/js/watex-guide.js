/* The user guide: one field for the words, and the data that the reader
   has. The parts fold, so the whole guide is in one view. The address
   keeps the choices: ?q=clay&have=ERT. Without JavaScript, the page is
   the complete list. */
import { focusWithSlash, mark, pattern, plain } from "./watex-search.js";

const outline = document.querySelector(".wx-outline-root");
const make = (tag, className, text = "") => {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = text;
  return node;
};
const plural = (number) => `${number} ${number === 1 ? "chapter" : "chapters"}`;
const direct = (node, name) => node.querySelector(`:scope > ${name}`);

/* --- What the guide holds ---------------------------------------- */
outline.classList.add("wx-guide");
const parts = [...outline.querySelectorAll(":scope > ul > li")].map(
  (item, i) => {
    const list = direct(item, "ul");
    const link = direct(item, "a");
    const button = make("button", "wx-part");
    button.type = "button";
    button.append(make("i", "fa-solid fa-chevron-right"), link.textContent);
    button.firstChild.ariaHidden = "true";
    const count = make("span", "wx-part-count");
    button.append(count);
    link.replaceWith(button);
    list.id = `wx-part-${i + 1}`;
    button.setAttribute("aria-controls", list.id);
    const chapters = [...list.children].map((chapter) => {
      const title = direct(chapter, "a");
      const { kinds, wish, words } = chapter.dataset;
      const line = make("p", "wx-wish", wish);
      if (wish) title.after(line);
      const panel = direct(chapter, "details");
      panel?.removeAttribute("name");
      return {
        item: chapter,
        title,
        line,
        panel,
        kinds: kinds ? kinds.split("|") : [],
        text: plain(`${title.textContent} ${wish} ${words}`),
        sections: [...chapter.querySelectorAll("details li")].map((node) => ({
          item: node,
          text: plain(direct(node, "a").textContent),
        })),
      };
    });
    return { item, list, button, count, chapters, kept: false };
  },
);
const chapters = parts.flatMap((part) => part.chapters);

/* --- The field and the data -------------------------------------- */
const box = make("form", "wx-api-search wx-guide-search");
box.setAttribute("role", "search");
box.innerHTML = `
  <i class="fa-solid fa-magnifying-glass" aria-hidden="true"></i>
  <input type="search" autocomplete="off" spellcheck="false"
    aria-label="Search the guide"
    placeholder="Search the guide: clay, topography, forage...">
  <kbd aria-hidden="true">/</kbd>`;
const input = box.querySelector("input");
const bar = make("div", "wx-have");
bar.setAttribute("role", "group");
bar.ariaLabel = "The data that you have";
bar.append(make("span", "", "I have"));
const kinds = outline.dataset.kinds.split("|").map((kind) => {
  const button = make("button", "", kind);
  button.type = "button";
  button.dataset.kind = kind;
  button.setAttribute("aria-pressed", "false");
  bar.append(button);
  return button;
});
const line = make("div", "wx-log-line");
const status = make("p", "");
status.setAttribute("role", "status");
const clear = make("button", "", "Clear");
const all = make("button", "");
clear.type = all.type = "button";
line.append(status, clear, all);
const none = make("p", "wx-api-none", "No chapter matches here. ");
const everywhere = make("a", "", "Search the whole documentation");
none.append(everywhere);
const first = outline.previousElementSibling; // How to read the guide.
first.before(box, bar, line, none);

/* --- Search ------------------------------------------------------ */
const chosen = () =>
  kinds.find((button) => button.ariaPressed === "true")?.dataset.kind ?? "";
const isFiltered = () => Boolean(input.value.trim() || chosen());
const isOpen = ({ button }) => button.ariaExpanded === "true";
const open = (part, on) => {
  part.button.setAttribute("aria-expanded", on);
  // The search of the browser still finds what is closed.
  if (on) part.list.removeAttribute("hidden");
  else part.list.setAttribute("hidden", "until-found");
};
const nameAll = () => {
  const shown = parts.filter(({ item }) => !item.hidden);
  all.hidden = !shown.length;
  all.textContent = shown.every(isOpen) ? "Close all" : "Open all";
};

let hadWords = false;
let wasFiltered = false;
const filter = () => {
  const patterns = plain(input.value)
    .split(/\s+/)
    .filter(Boolean)
    .map(pattern);
  const has = (text, word) => text.search(word) >= 0;
  const kind = chosen();
  const filtered = isFiltered();
  let total = 0;
  const hits = [];

  parts.forEach((part) => {
    let count = 0;
    part.chapters.forEach((chapter) => {
      const { item, title, line: wish, panel, text, sections } = chapter;
      // A section answers when it holds a word that its chapter lacks,
      // or a word of its own, and the two together hold them all.
      const found = sections.filter(
        (section) =>
          patterns.some((word) => has(section.text, word)) &&
          patterns.every((word) => has(section.text, word) || has(text, word)),
      );
      const whole = patterns.every((word) => has(text, word));
      const shown =
        (!kind || chapter.kinds.includes(kind)) && (whole || found.length > 0);
      item.hidden = !shown;
      count += shown;
      sections.forEach((section) => {
        section.item.hidden =
          patterns.length > 0 &&
          !found.some(({ item: node }) => section.item.contains(node));
      });
      if (panel) {
        if (patterns.length) panel.open = shown && found.length > 0;
        else if (hadWords) panel.open = false;
        item.classList.toggle("wx-no-section", patterns.length > 0);
      }
      if (shown) {
        hits.push(title, wish, ...found.map(({ item: node }) => direct(node, "a")));
      }
    });
    total += count;
    part.item.hidden = !count;
    part.count.textContent =
      count === part.chapters.length
        ? plural(count)
        : `${count} of ${plural(part.chapters.length)}`;
    if (filtered) open(part, count > 0);
    else if (wasFiltered) open(part, part.kept);
  });
  hadWords = patterns.length > 0;
  wasFiltered = filtered;
  first.hidden = filtered;
  status.textContent = filtered
    ? `${total} of ${plural(chapters.length)}`
    : `${plural(chapters.length)} in ${parts.length} parts`;
  clear.hidden = !filtered;
  none.hidden = total > 0;
  everywhere.href = `../search.html?q=${encodeURIComponent(input.value)}`;
  nameAll();
  mark(hits, patterns);
};

/* --- The address ------------------------------------------------- */
const choose = (kind) =>
  kinds.forEach((button) =>
    button.setAttribute("aria-pressed", button.dataset.kind === kind),
  );
const change = () => {
  filter();
  const asked = new URLSearchParams();
  if (input.value.trim()) asked.set("q", input.value.trim());
  if (chosen()) asked.set("have", chosen());
  const query = asked.toString();
  history.replaceState(null, "", location.pathname + (query && `?${query}`));
};

input.addEventListener("input", change);
box.addEventListener("submit", (event) => event.preventDefault());
input.addEventListener("keydown", (event) => {
  if (event.key !== "Escape" || !input.value) return;
  event.preventDefault();
  input.value = "";
  change();
});
kinds.forEach((button) =>
  button.addEventListener("click", () => {
    choose(button.ariaPressed === "true" ? "" : button.dataset.kind);
    change();
  }),
);
clear.addEventListener("click", () => {
  input.value = "";
  choose("");
  change();
  input.focus();
});
const fold = (part, on) => {
  open(part, on);
  if (!isFiltered()) part.kept = on;
  nameAll();
};
parts.forEach((part) => {
  part.button.addEventListener("click", () => fold(part, !isOpen(part)));
  part.list.addEventListener("beforematch", () => fold(part, true));
});
all.addEventListener("click", () => {
  const on = all.textContent === "Open all";
  parts.forEach((part) => fold(part, on));
});
focusWithSlash(input);

parts.forEach((part) => open(part, false));
const asked = new URLSearchParams(location.search);
input.value = asked.get("q") ?? "";
choose(asked.get("have") ?? "");
filter();
