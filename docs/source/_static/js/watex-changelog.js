/* The changelog: one field for the words, one menu for the versions and
   the badges for the kinds of change. The versions fold, and only the
   newest is open at first. The address keeps the choices, so a search
   can be shared: ?q=topography&kind=Fix&since=2.1.0. Without
   JavaScript, the page is the complete list. */
const legend = document.querySelector(".wx-legend");
const article = legend.closest("section");
const plain = (text) =>
  text
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase();
const make = (tag, className, text = "") => {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = text;
  return node;
};
const plural = (number) => `${number} ${number === 1 ? "change" : "changes"}`;

/* --- What the page holds ---------------------------------------- */
const versions = [
  ...article.querySelectorAll(":scope > section[id^='changelog-']"),
].map((section) => {
  const heading = section.querySelector("h2");
  const name = [...heading.childNodes]
    .filter((node) => node.nodeType === Node.TEXT_NODE)
    .map((node) => node.data)
    .join("")
    .trim();

  // The title opens and closes the version. Its date stays in view.
  const button = make("button", "wx-fold");
  button.type = "button";
  const link = heading.querySelector(".headerlink");
  button.append(...[...heading.childNodes].filter((node) => node !== link));
  button.prepend(make("i", "fa-solid fa-chevron-right"));
  button.firstChild.ariaHidden = "true";
  heading.prepend(button);
  const date = heading.nextElementSibling;
  date.classList.add("wx-fold-date");
  const count = make("span", "wx-fold-count");
  date.append(count);

  const body = make("div", "wx-fold-body");
  while (date.nextSibling) body.append(date.nextSibling);
  body.id = `${section.id}-changes`;
  button.setAttribute("aria-controls", body.id);
  section.append(body);

  const version = { section, name, button, count, body, kept: false };
  version.entries = [...body.querySelectorAll("li")]
    .filter((item) => item.querySelector(":scope > p > .wx-badge"))
    .map((item) => {
      const rubric = item.parentElement.previousElementSibling;
      const title = rubric?.matches(".rubric") ? rubric.textContent : "";
      const usual = [...item.querySelectorAll("[data-words]")].flatMap(
        (node) => node.dataset.words.split(" "),
      );
      const short = usual.filter((word) => /^[A-Z]{2,}$/.test(word));
      return {
        item,
        kinds: [...item.querySelectorAll(".wx-badge")].map(
          (badge) => badge.textContent,
        ),
        text: plain(`${title} ${item.textContent} ${short.join(" ")}`),
        usual: plain(usual.join(" ")),
      };
    });
  return version;
});
const entries = versions.flatMap((version) => version.entries);

/* --- The field, the menu and the badges ------------------------- */
const box = make("form", "wx-api-search wx-log-search");
box.setAttribute("role", "search");
box.innerHTML = `
  <i class="fa-solid fa-magnifying-glass" aria-hidden="true"></i>
  <input type="search" autocomplete="off" spellcheck="false"
    aria-label="Search the changes"
    placeholder="Search a change: topography, VES, SBC...">
  <kbd aria-hidden="true">/</kbd>
  <select aria-label="Choose the versions">
    <option value="">All versions</option>
    <optgroup label="What changed since"></optgroup>
    <optgroup label="One version"></optgroup>
  </select>`;
const input = box.querySelector("input");
const menu = box.querySelector("select");
const [since, only] = menu.querySelectorAll("optgroup");
versions.forEach(({ name }, i) => {
  if (i) since.append(new Option(`Since ${name}`, `since ${name}`));
  only.append(new Option(`Only ${name}`, `only ${name}`));
});
legend.before(box);

const kinds = [...legend.querySelectorAll(".wx-badge")].map((badge) => {
  const button = make("button", badge.className, badge.textContent);
  button.type = "button";
  button.dataset.kind = badge.textContent;
  button.title = badge.closest("p").lastChild.textContent.trim();
  button.append(make("span", "wx-kind-count"));
  button.setAttribute("aria-pressed", "false");
  return button;
});
const bar = make("div", "wx-kinds");
bar.setAttribute("role", "group");
bar.ariaLabel = "Kinds of change";
bar.append(...kinds);
legend.replaceWith(bar);

const line = make("div", "wx-log-line");
const status = make("p", "");
status.setAttribute("role", "status");
const clear = make("button", "", "Clear");
const all = make("button", "");
clear.type = all.type = "button";
line.append(status, clear, all);
bar.after(line);

const none = make("p", "wx-api-none", "No change matches here. ");
const everywhere = make("a", "", "Search the whole documentation");
none.append(everywhere);
line.after(none);

/* --- Search ------------------------------------------------------ */
// A short word is the start of a word: "ip" is not in "recipe". A long
// one can be inside, as "sounding" in "VerticalSounding".
const pattern = (word) => {
  const root = word.length > 4 ? word.replace(/s$/, "") : word;
  const safe = root.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  return new RegExp(root.length > 3 ? safe : `(?<![a-z0-9])${safe}`, "g");
};
const isFiltered = () =>
  Boolean(input.value.trim() || menu.value || chosen().length);
const chosen = () =>
  kinds
    .filter((button) => button.ariaPressed === "true")
    .map((button) => button.dataset.kind);

const isOpen = ({ button }) => button.ariaExpanded === "true";
const open = (version, on) => {
  version.button.setAttribute("aria-expanded", on);
  // The search of the browser still finds what is closed.
  if (on) version.body.removeAttribute("hidden");
  else version.body.setAttribute("hidden", "until-found");
};
const nameAll = () => {
  const shown = versions.filter(({ section }) => !section.hidden);
  all.hidden = !shown.length;
  all.textContent = shown.every(isOpen) ? "Close all" : "Open all";
};

// The words that were found are marked, without a change in the page.
const mark = (patterns) => {
  if (!CSS.highlights) return;
  CSS.highlights.delete("wx-found");
  if (!patterns.length) return;
  const found = new Highlight();
  entries.forEach(({ item }) => {
    if (item.hidden) return;
    const walk = document.createTreeWalker(item, NodeFilter.SHOW_TEXT);
    while (walk.nextNode()) {
      const node = walk.currentNode;
      if (node.parentElement.closest(".wx-badge")) continue;
      const text = plain(node.data);
      if (text.length !== node.length) continue; // An accent was cut.
      patterns.forEach((word) => {
        for (const hit of text.matchAll(word)) {
          const range = new Range();
          range.setStart(node, hit.index);
          range.setEnd(node, hit.index + hit[0].length);
          found.add(range);
        }
      });
    }
  });
  CSS.highlights.set("wx-found", found);
};

let wasFiltered = false;
const filter = () => {
  const patterns = plain(input.value)
    .split(/\s+/)
    .filter(Boolean)
    .map(pattern);
  // A word that no entry holds, such as "forage", can be a usual word
  // of a method that the entry names.
  const tests = patterns.map((word) => {
    const key = entries.some(({ text }) => text.search(word) >= 0)
      ? "text"
      : "usual";
    return (entry) => entry[key].search(word) >= 0;
  });
  const names = chosen();
  const [side, name] = menu.value.split(" ");
  const place = versions.findIndex((version) => version.name === name);
  const filtered = isFiltered();
  const numbers = {};
  let total = 0;

  versions.forEach((version, i) => {
    const inside =
      !side || (side === "since" ? i < place : i === place);
    let count = 0;
    version.entries.forEach((entry) => {
      const found = inside && tests.every((test) => test(entry));
      if (found) {
        entry.kinds.forEach((kind) => {
          numbers[kind] = (numbers[kind] ?? 0) + 1;
        });
      }
      const shown =
        found &&
        (!names.length || entry.kinds.some((kind) => names.includes(kind)));
      entry.item.hidden = !shown;
      count += shown;
    });
    total += count;
    version.section.hidden = !count;
    version.count.textContent =
      count === version.entries.length
        ? plural(count)
        : `${count} of ${plural(version.entries.length)}`;
    // A title without any entry left goes too.
    version.body.querySelectorAll("ul").forEach((list) => {
      if (list.closest("li")) return;
      list.hidden = [...list.children].every((item) => item.hidden);
      const title = list.previousElementSibling;
      if (title?.matches(".rubric")) title.hidden = list.hidden;
    });
    version.body.querySelectorAll("section").forEach((part) => {
      part.hidden = [...part.querySelectorAll("li")].every(
        (item) => item.hidden,
      );
    });
    if (filtered) open(version, true);
    else if (wasFiltered) open(version, version.kept);
  });
  wasFiltered = filtered;

  kinds.forEach((button) => {
    button.lastChild.textContent = numbers[button.dataset.kind] ?? 0;
  });
  status.textContent = filtered
    ? `${total} of ${plural(entries.length)}`
    : `${plural(entries.length)} in ${versions.length} versions`;
  clear.hidden = !filtered;
  none.hidden = total > 0;
  everywhere.href = `../search.html?q=${encodeURIComponent(input.value)}`;
  nameAll();
  mark(patterns);
};

/* --- The address ------------------------------------------------- */
const read = () => {
  const asked = new URLSearchParams(location.search);
  input.value = asked.get("q") ?? "";
  menu.value = "";
  for (const side of ["since", "only"]) {
    const value = `${side} ${asked.get(side)}`;
    if ([...menu.options].some((option) => option.value === value))
      menu.value = value;
  }
  const names = asked.getAll("kind");
  kinds.forEach((button) =>
    button.setAttribute("aria-pressed", names.includes(button.dataset.kind)),
  );
};
const write = () => {
  const asked = new URLSearchParams();
  if (input.value.trim()) asked.set("q", input.value.trim());
  if (menu.value) asked.set(...menu.value.split(" "));
  chosen().forEach((kind) => asked.append("kind", kind));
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
  // From far down the page, go back to the first result.
  if (box.getBoundingClientRect().top > bar.getBoundingClientRect().top)
    article.scrollIntoView({ behavior: "instant" });
};
const reset = () => {
  input.value = "";
  menu.value = "";
  kinds.forEach((button) => button.setAttribute("aria-pressed", "false"));
};

/* --- Links to a version, from the banner, SBC and the contents ---- */
const show = (id) => {
  const target = id ? document.getElementById(id) : null;
  const version = versions.find(({ section }) => section.contains(target));
  if (!version) return;
  if (target.closest("[hidden]:not(.wx-fold-body)")) {
    reset();
    filter();
    history.replaceState(null, "", `${location.pathname}#${id}`);
  }
  open(version, true);
  if (!isFiltered()) version.kept = true;
  nameAll();
  target.scrollIntoView({ behavior: "instant" });
};
const showAddress = () => show(decodeURIComponent(location.hash.slice(1)));

input.addEventListener("input", change);
menu.addEventListener("change", change);
box.addEventListener("submit", (event) => event.preventDefault());
input.addEventListener("keydown", (event) => {
  if (event.key !== "Escape" || !input.value) return;
  event.preventDefault();
  input.value = "";
  change();
});
kinds.forEach((button) =>
  button.addEventListener("click", () => {
    button.setAttribute("aria-pressed", button.ariaPressed !== "true");
    change();
  }),
);
clear.addEventListener("click", () => {
  reset();
  change();
  input.focus();
});
const fold = (version, on) => {
  open(version, on);
  if (!isFiltered()) version.kept = on;
  nameAll();
};
versions.forEach((version) => {
  version.button.addEventListener("click", () =>
    fold(version, !isOpen(version)),
  );
  version.body.addEventListener("beforematch", () => fold(version, true));
});
all.addEventListener("click", () => {
  const on = all.textContent === "Open all";
  versions.forEach((version) => fold(version, on));
});
document.addEventListener("keydown", (event) => {
  if (event.key !== "/" || event.ctrlKey || event.metaKey) return;
  if (event.target.closest("input, textarea, select, dialog")) return;
  event.preventDefault();
  input.focus();
});
// A second click on the same link of the contents changes no address.
document.addEventListener("click", (event) => {
  const link = event.target.closest('a[href^="#"]');
  if (link?.hash === location.hash) showAddress();
});
addEventListener("hashchange", showAddress);
addEventListener("load", showAddress);

versions.forEach((version, i) => {
  version.kept = i === 0;
  open(version, version.kept);
});
read();
filter();
showAddress();
