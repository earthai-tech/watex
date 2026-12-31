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

/* The steps of the home page. The reader chooses, and the drawing of
 * the step moves once. Without JavaScript, all the drawings show. */
const story = document.querySelector(".wx-story");
if (story) {
  const steps = [...story.querySelectorAll(".wx-step")];
  const show = (chosen, move = true) => {
    story.classList.toggle("is-ready", move);
    steps.forEach((step, i) => {
      step.setAttribute("aria-selected", i === chosen);
      step.tabIndex = i === chosen ? 0 : -1;
      document.getElementById(step.getAttribute("aria-controls")).hidden =
        i !== chosen;
    });
  };
  steps.forEach((step, i) => {
    step.addEventListener("click", () => show(i));
    step.addEventListener("keydown", (event) => {
      const move = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 };
      if (!(event.key in move)) return;
      event.preventDefault();
      const next = (i + move[event.key] + steps.length) % steps.length;
      show(next);
      steps[next].focus();
    });
  });
  // The borehole first: its drawing holds the whole answer.
  show(steps.findIndex((step) => step.id === "step-borehole"), false);
}

/* The tools of the home page: nine short blocks, and the links of the one
 * that the reader opens. Without JavaScript, all the links show. */
const tools = document.querySelector(".wx-tools");
if (tools) {
  const wide = window.matchMedia("(min-width: 601px)");
  const blocks = Array.from(tools.children, (block, index) => {
    const head = document.createElement("div");
    const button = document.createElement("button");
    const title = block.querySelector("h3");
    const links = block.lastElementChild;
    head.className = "wx-tool-head";
    button.type = "button";
    button.textContent = title.textContent;
    title.replaceChildren(button);
    head.append(...Array.from(block.children).slice(0, 3));
    block.prepend(head);
    links.id = `wx-tool-${index}`;
    links.classList.add("wx-tool-links");
    links.classList.toggle("is-long", links.children.length > 6);
    links.dataset.title = title.textContent;
    button.setAttribute("aria-controls", links.id);
    return { block, button };
  });
  const open = (chosen) => {
    for (const { block, button } of blocks) {
      block.classList.toggle("is-open", block === chosen);
      button.setAttribute("aria-expanded", String(block === chosen));
    }
  };
  for (const { block, button } of blocks) {
    button.addEventListener("click", () => {
      // On a phone, a second touch closes the block.
      const close = block.classList.contains("is-open") && !wide.matches;
      open(close ? null : block);
    });
  }
  const first = tools.querySelector("[data-first]");
  open(wide.matches ? first : null);
  wide.addEventListener("change", () => {
    if (wide.matches && !tools.querySelector(".is-open")) open(first);
  });
  tools.classList.add("is-short");
}

/* The gallery: one large plot, and a small picture of each one beside
 * it. Nothing moves until the reader chooses a picture. Then its plot
 * plays once. Without this script, the page shows all the plots in a
 * grid. */
const gallery = document.querySelector(".wx-shows");
if (gallery) {
  const shows = [...gallery.querySelectorAll(".wx-show")];
  const names = shows.map((show) => show.querySelector("h3 a").textContent);
  const moves = matchMedia("(prefers-reduced-motion: no-preference)").matches;
  const wall = document.createElement("div");
  wall.className = "wx-wall";
  wall.setAttribute("role", "tablist");
  wall.setAttribute("aria-label", "The plots of the gallery");
  const tiles = shows.map((show, i) => {
    const tile = document.createElement("button");
    const picture = show.querySelector("svg").cloneNode(true);
    picture.removeAttribute("role");
    picture.removeAttribute("aria-label");
    picture.setAttribute("aria-hidden", "true");
    const name = document.createElement("span");
    name.textContent = names[i];
    tile.type = "button";
    tile.id = `wx-tile-${i}`;
    tile.className = "wx-tile";
    tile.setAttribute("role", "tab");
    tile.setAttribute("aria-controls", `wx-show-${i}`);
    tile.append(picture, name);
    show.id = `wx-show-${i}`;
    show.setAttribute("role", "tabpanel");
    show.setAttribute("aria-labelledby", tile.id);
    return tile;
  });
  wall.append(...tiles);
  gallery.append(wall);
  gallery.classList.add("is-wall");
  // A small picture has no words, so its drawing can take their place.
  tiles.forEach((tile) => {
    const picture = tile.firstChild;
    const { x, y, width, height } = picture.getBBox();
    picture.setAttribute("viewBox", `${x} ${y} ${width} ${height}`);
  });

  let current = 0;

  const label = (i, on) => {
    shows[i].classList.toggle("is-ready", on);
    shows[i]
      .querySelector(".wx-play")
      .setAttribute("aria-label", `${on ? "Stop" : "Play"}: ${names[i]}`);
  };
  const choose = (chosen) => {
    label(current, false);
    current = chosen;
    shows.forEach((show, i) => {
      show.classList.toggle("is-shown", i === chosen);
      show.inert = i !== chosen;
      tiles[i].setAttribute("aria-selected", i === chosen);
      tiles[i].tabIndex = i === chosen ? 0 : -1;
    });
    // On a phone, the row of pictures follows the plot.
    const tile = tiles[chosen];
    wall.scrollTo({
      left: tile.offsetLeft - (wall.clientWidth - tile.offsetWidth) / 2,
      behavior: moves ? "smooth" : "auto",
    });
  };
  const play = () => {
    if (!moves) return;
    const chosen = current;
    label(chosen, true);
    Promise.all(
      shows[chosen]
        .getAnimations({ subtree: true })
        .filter((move) => move instanceof CSSAnimation)
        .map((move) => move.finished),
    ).then(
      () => {
        if (chosen === current) label(chosen, false);
      },
      () => {}, // Stopped before its end.
    );
  };

  shows.forEach((show, i) => {
    const button = show.querySelector(".wx-play");
    button.hidden = !moves;
    button.addEventListener("click", () => {
      if (show.classList.contains("is-ready")) label(i, false);
      else play();
    });
    tiles[i].addEventListener("click", () => {
      choose(i);
      play();
    });
    tiles[i].addEventListener("keydown", (event) => {
      const move = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 };
      if (!(event.key in move)) return;
      event.preventDefault();
      const to = (i + move[event.key] + tiles.length) % tiles.length;
      tiles[to].click();
      tiles[to].focus({ preventScroll: true });
    });
  });
  // Out of sight, a plot stops.
  new IntersectionObserver(([entry]) => {
    if (!entry.isIntersecting) label(current, false);
  }).observe(gallery);
  choose(0);
}

/* The search box of the API page. It hides the rows without the words
 * of the reader, and shows the methods that have them. */
const rows = [...document.querySelectorAll("tr[data-methods]")];
if (rows.length) {
  const simplify = (text) =>
    text
      .normalize("NFD")
      .replace(/[\u0300-\u036f]/g, "")
      .toLowerCase();
  // "plot_map" answers to "plot", "map" and "plot_m".
  const answers = (name, word) =>
    `_${simplify(name)}`.includes(`_${word}`);
  const items = rows.map((row) => {
    const link = row.querySelector("a");
    const section = row.closest("section");
    return {
      row,
      link,
      section,
      name: simplify(link.textContent),
      methods: JSON.parse(row.dataset.methods),
      usual: simplify(row.dataset.words).split(" "),
      text: simplify(
        [
          row.lastElementChild.textContent,
          section.querySelector("h2").firstChild.textContent,
          row.dataset.words,
        ].join(" "),
      ).split(/[^a-z0-9]+/),
    };
  });
  const sections = new Set(items.map((item) => item.section));

  const box = document.createElement("form");
  box.className = "wx-api-search";
  box.setAttribute("role", "search");
  box.innerHTML = `
    <i class="fa-solid fa-magnifying-glass" aria-hidden="true"></i>
    <input type="search" autocomplete="off" spellcheck="false"
      aria-label="Search the API"
      placeholder="Search a class, a function or a method">
    <kbd aria-hidden="true">/</kbd>
    <p role="status"></p>`;
  const input = box.querySelector("input");
  const status = box.querySelector("p");
  document.querySelector(".bd-article h1").after(box);

  const none = document.createElement("p");
  none.className = "wx-api-none";
  none.hidden = true;
  const everywhere = document.createElement("a");
  everywhere.textContent = "Search the whole documentation";
  none.append("No name matches here. ", everywhere);
  box.after(none);

  let found = [];
  const filter = () => {
    const words = simplify(input.value).split(/\s+/).filter(Boolean);
    found = items.filter((item) => {
      const hits = item.methods.filter((name) =>
        words.some((word) => answers(name, word)),
      );
      const shown =
        !words.length ||
        words.every(
          (word) =>
            item.name.includes(word) ||
            item.text.some((part) => part.startsWith(word)) ||
            hits.some((name) => answers(name, word)),
        );
      item.row.hidden = !shown;
      item.row.querySelector(".wx-api-methods")?.remove();
      if (words.length && shown && hits.length) {
        const list = document.createElement("p");
        list.className = "wx-api-methods";
        hits.forEach((name) => {
          const link = document.createElement("a");
          link.href = `${item.link.href}.${name}`;
          link.textContent = `.${name}`;
          list.append(link);
        });
        item.row.lastElementChild.append(list);
      }
      return shown;
    });
    sections.forEach((section) => {
      section.hidden = !found.some((item) => item.section === section);
    });
    status.textContent = words.length
      ? `${found.length} of ${items.length} names`
      : `${items.length} names`;
    none.hidden = found.length > 0;
    everywhere.href = `../search.html?q=${encodeURIComponent(input.value)}`;
    // Enter opens the closest name.
    const query = words.join("_");
    const score = ({ name, usual }) => {
      if (name === query) return 0;
      if (usual.includes(query)) return 1;
      if (name.startsWith(query)) return 2;
      return name.includes(query) ? 3 : 4;
    };
    found.sort((a, b) => score(a) - score(b));
    return words.length > 0;
  };
  input.addEventListener("input", () => {
    filter();
    scrollTo({ top: 0, behavior: "instant" }); // The list is shorter.
  });
  input.addEventListener("keydown", (event) => {
    if (event.key !== "Escape") return;
    input.value = "";
    filter();
  });
  box.addEventListener("submit", (event) => {
    event.preventDefault();
    if (filter()) location.href = (found[0]?.link ?? everywhere).href;
  });
  document.addEventListener("keydown", (event) => {
    if (event.key !== "/" || event.ctrlKey || event.metaKey) return;
    if (event.target.closest("input, textarea, select, dialog")) return;
    event.preventDefault();
    input.focus();
  });
  filter(); // The browser may keep the words after "Back".
}

/* The table of the versions scrolls in its own box. The field above it
   keeps the versions that have all the words. */
const versions = document.querySelector("table.wx-version-table");
if (versions) {
  const plain = (text) =>
    text.normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase();
  const pane = versions.parentElement;
  pane.tabIndex = 0;
  pane.setAttribute("role", "region");
  pane.setAttribute("aria-label", "All the versions");
  const rows = [...versions.tBodies[0].rows].map((row) => ({
    row,
    text: plain(row.textContent),
  }));

  const box = document.createElement("div");
  box.className = "wx-api-search wx-versions-search";
  box.setAttribute("role", "search");
  box.innerHTML = `
    <i class="fa-solid fa-magnifying-glass" aria-hidden="true"></i>
    <input type="search" autocomplete="off" spellcheck="false"
      aria-label="Search the versions"
      placeholder="Search a version or a word, such as 0.29 or quarry">
    <p role="status"></p>`;
  const input = box.querySelector("input");
  const status = box.querySelector("p");
  pane.before(box);

  const filter = () => {
    const words = plain(input.value).split(/\s+/).filter(Boolean);
    let count = 0;
    rows.forEach(({ row, text }) => {
      row.hidden = !words.every((word) => text.includes(word));
      count += !row.hidden;
    });
    pane.hidden = !count;
    status.textContent = words.length
      ? `${count} of ${rows.length} versions`
      : `${rows.length} versions`;
    pane.scrollTop = 0;
  };
  input.addEventListener("input", filter);
  input.addEventListener("keydown", (event) => {
    if (event.key !== "Escape") return;
    input.value = "";
    filter();
  });
  filter(); // The browser may keep the words after "Back".

  // SBC and the changelog link to one version: bring it into view.
  const show = () => {
    const id = decodeURIComponent(location.hash.slice(1));
    const row = id && document.getElementById(id)?.closest("tr");
    if (!row || !versions.contains(row)) return;
    if (row.hidden) {
      input.value = "";
      filter();
    }
    pane.scrollTop = row.offsetTop - versions.tHead.offsetHeight;
    box.scrollIntoView({ block: "center" });
  };
  addEventListener("hashchange", show);
  addEventListener("load", show);
}

/* The story of WATex opens in a box over the page, one chapter at a
   time. Without JavaScript, the link opens the page of the story. */
const tale = document.querySelector(".wx-tale");
if (tale?.showModal) {
  const chapters = [...tale.querySelectorAll(".wx-episode")];
  const steps = [...tale.querySelectorAll("[data-step]")];
  const place = tale.querySelector(".wx-tale-place");
  let now = 0;
  const show = (number) => {
    now = Math.min(Math.max(number, 0), chapters.length - 1);
    chapters.forEach((chapter, i) => {
      chapter.hidden = i !== now;
    });
    place.textContent = `${now + 1} / ${chapters.length}`;
    steps[0].disabled = now === 0;
    steps[1].disabled = now === chapters.length - 1;
    const text = chapters[now].querySelector(".wx-episode-text");
    chapters[now].scrollTop = 0;
    text.scrollTop = 0;
    text.tabIndex = 0; // The arrows up and down move the text.
    text.focus({ preventScroll: true });
  };
  document.querySelectorAll("[data-tale-open]").forEach((link) => {
    link.addEventListener("click", (event) => {
      if (event.ctrlKey || event.metaKey || event.shiftKey) return;
      event.preventDefault();
      tale.showModal();
      show(0);
    });
  });
  steps.forEach((button) => {
    button.addEventListener("click", () =>
      show(now + Number(button.dataset.step)),
    );
  });
  tale.addEventListener("keydown", (event) => {
    if (event.key === "ArrowRight") show(now + 1);
    if (event.key === "ArrowLeft") show(now - 1);
    // The theme keeps Escape for its search box.
    if (event.key === "Escape") tale.close();
  });
  tale
    .querySelector(".wx-tale-close")
    .addEventListener("click", () => tale.close());
  // A click beside the box closes it.
  tale.addEventListener("click", (event) => {
    if (event.target === tale) tale.close();
  });
}

/* One button for each group of the publications, with its number. */
const publications = document.querySelectorAll(".wx-publication");
if (publications.length) {
  const groups = [
    ...new Set([...publications].map((paper) => paper.closest("section"))),
  ];
  const bar = document.createElement("div");
  bar.className = "wx-families";
  const add = (text, number, group) => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = `${text} (${number})`;
    button.setAttribute("aria-pressed", !group);
    button.addEventListener("click", () => {
      groups.forEach((other) => {
        other.hidden = Boolean(group) && other !== group;
      });
      [...bar.children].forEach((other) =>
        other.setAttribute("aria-pressed", other === button),
      );
    });
    bar.append(button);
  };
  add("All", publications.length);
  groups.forEach((group) => {
    // Without its number, nor the sign of the link beside it.
    const title = [...group.querySelector("h2").childNodes]
      .filter((node) => node.nodeType === Node.TEXT_NODE)
      .map((node) => node.data)
      .join("")
      .trim();
    const papers = group.querySelectorAll(".wx-publication");
    add(title, papers.length, group);
  });
  groups[0].before(bar);
  // A link of the contents shows its group again.
  addEventListener("hashchange", () => {
    const place = document.getElementById(location.hash.slice(1));
    if (!place?.closest("section[hidden]")) return;
    bar.firstElementChild.click();
    place.scrollIntoView();
  });
}

/* A video opens in a box over the page. YouTube keeps the video, and
   nothing is asked from it before the click. Without JavaScript, the
   link opens the page of YouTube. */
for (const link of document.querySelectorAll("a[data-video]")) {
  link.addEventListener("click", (event) => {
    if (event.ctrlKey || event.metaKey || event.shiftKey) return;
    event.preventDefault();
    const { video, title } = link.dataset;
    const box = document.createElement("dialog");
    box.className = "wx-player";
    box.ariaLabel = title;
    box.innerHTML = `
      <iframe allow="autoplay; encrypted-media; fullscreen;
          picture-in-picture" allowfullscreen
        referrerpolicy="strict-origin-when-cross-origin"></iframe>
      <div class="wx-player-bar">
        <a target="_blank" rel="noopener">Open on YouTube</a>
        <button type="button"><i class="fa-solid fa-xmark"
          aria-hidden="true"></i> Close</button>
      </div>`;
    const player = box.querySelector("iframe");
    player.title = title;
    player.src =
      `https://www.youtube-nocookie.com/embed/${video}` +
      "?autoplay=1&rel=0";
    box.querySelector("a").href = link.href;
    const close = box.querySelector("button");
    close.addEventListener("click", () => box.close());
    box.addEventListener("click", (press) => {
      if (press.target === box) box.close();
    });
    // The theme keeps Escape for its search box.
    box.addEventListener("keydown", (press) => {
      if (press.key === "Escape") box.close();
    });
    // The sound stops with the box.
    box.addEventListener("close", () => {
      box.remove();
      link.focus();
    });
    document.body.append(box);
    box.showModal();
    close.focus();
  });
}

/* The papers move by one, from right to left, and the first one comes
   back after the last. They wait while somebody reads them. */
const papers = document.querySelector(".wx-papers");
if (papers) {
  const row = papers.querySelector(".wx-papers-row");
  const [before, stop, next] = papers.querySelectorAll("[data-paper]");
  const still = matchMedia("(prefers-reduced-motion: reduce)");
  let seen = false;
  let stopped = still.matches;
  let moving = false;
  const move = async (side) => {
    if (moving) return;
    moving = true;
    const width = () =>
      row.firstElementChild.offsetWidth +
      parseFloat(getComputedStyle(row).columnGap);
    if (side < 0) row.prepend(row.lastElementChild);
    const away = `translateX(${-width()}px)`;
    const path = side < 0 ? [away, "none"] : ["none", away];
    await row.animate(
      path.map((transform) => ({ transform })),
      { duration: still.matches ? 0 : 700, easing: "ease-in-out" },
    ).finished;
    if (side > 0) row.append(row.firstElementChild);
    moving = false;
  };
  const mark = () => {
    const icon = stopped ? "fa-play" : "fa-pause";
    stop.firstElementChild.className = `fa-solid ${icon}`;
    stop.ariaLabel = stopped ? "Move the papers" : "Stop the papers";
  };
  papers.classList.add("is-moving");
  [before, stop, next].forEach((button) => {
    button.hidden = false;
  });
  before.addEventListener("click", () => move(-1));
  next.addEventListener("click", () => move(1));
  stop.addEventListener("click", () => {
    stopped = !stopped;
    mark();
  });
  mark();
  new IntersectionObserver(([entry]) => {
    seen = entry.isIntersecting;
  }).observe(papers);
  setInterval(() => {
    const read =
      papers.querySelector(".wx-papers-window").matches(":hover") ||
      row.contains(document.activeElement) ||
      document.querySelector("dialog[open]");
    if (seen && !stopped && !read && !document.hidden) move(1);
  }, 6000);
}

/* Without a mouse, the first tap turns the card of an institution, and
   the second one opens its page. */
for (const card of document.querySelectorAll(".wx-flip")) {
  card.addEventListener("click", (event) => {
    if (!matchMedia("(hover: none)").matches) return;
    if (card.classList.contains("is-flipped")) return;
    event.preventDefault();
    document
      .querySelectorAll(".wx-flip.is-flipped")
      .forEach((other) => other.classList.remove("is-flipped"));
    card.classList.add("is-flipped");
  });
}

/* The logos of "Who uses WATex" move once, when the reader arrives. */
const users = document.querySelector(".wx-users");
if (users && !matchMedia("(prefers-reduced-motion: reduce)").matches) {
  users.classList.add("is-waiting");
  new IntersectionObserver(
    ([entry], observer) => {
      if (!entry.isIntersecting) return;
      users.classList.replace("is-waiting", "is-seen");
      observer.disconnect();
    },
    { threshold: 0.3 },
  ).observe(users);
}

/* At Christmas, from 15 December to 6 January, the "ex" of the name
   wears a hat, and a little snow falls on the logo. It comes and goes
   each year with the date of the reader. Add ?hat to an address to see
   it on another day. */
const brand = document.querySelector(".navbar-brand .logo__title");
const day = new Date();
const today = (day.getMonth() + 1) * 100 + day.getDate();
const isChristmas = today >= 1215 || today <= 106;
if (
  brand?.textContent.trim() === "WATex" &&
  (isChristmas || new URLSearchParams(location.search).has("hat"))
) {
  const end = document.createElement("span");
  end.className = "wx-hat";
  end.textContent = "ex";
  end.insertAdjacentHTML(
    "beforeend",
    `<svg viewBox="0 0 64 44" aria-hidden="true">
      <path fill="#c8202f" d="M9 33C12 15 24 3 38 4c5 .5 9 3 12 7
        L42 17c5 5 8 10 9 16z"/>
      <path fill="#9c1421" d="M42 17c5 5 8 10 9 16h-9c1-6 0-11-4-16
        1-1 3-1 4 0z"/>
      <g class="wx-hat-tip">
        <path fill="#c8202f" d="M38 4c10 1 17 8 19 19l-7 1
          c-2-5-5-7-8-7l-6-6z"/>
        <circle cx="54" cy="25" r="6" fill="#fff" stroke="#c3ccd6"/>
      </g>
      <rect x="4" y="30" width="52" height="11" rx="5.5"
        fill="#fff" stroke="#c3ccd6"/>
    </svg>`,
  );
  brand.replaceChildren("WAT", end);

  /* The hat comes down on the name once in a visit, not on each page. */
  const hat = end.querySelector("svg");
  try {
    if (!sessionStorage.getItem("wx-hat")) hat.classList.add("is-new");
    sessionStorage.setItem("wx-hat", "1");
  } catch {
    /* The browser keeps nothing. The hat is there from the start. */
  }

  hat.addEventListener("animationend", (event) => {
    if (event.animationName === "wx-hat-land")
      hat.classList.remove("is-new");
  });

  /* The snow and the swing begin slowly and become calm slowly after
     some seconds, so they do not disturb the reading. The mouse on the
     logo starts them again, but never in the middle. */
  const logo = brand.closest(".navbar-brand");
  const snow = document.createElement("span");
  snow.className = "wx-snow";
  snow.setAttribute("aria-hidden", "true");
  for (let i = 0; i < 14; i += 1) {
    const flake = document.createElement("i");
    flake.innerHTML =
      '<svg viewBox="-5 -5 10 10"><path d="M0-4V4M-3.5-2 3.5 2M-3.5 2 3.5-2"/></svg>';
    flake.style.cssText =
      `left:${(i * 37 + 5) % 100}%;width:${6 + ((i * 7) % 4)}px;` +
      `animation-duration:${3 + ((i * 5) % 7) * 0.35}s;` +
      `animation-delay:${((i * 11) % 14) * 0.25}s`;
    snow.append(flake);
  }
  logo.append(snow);
  const play = () => logo.classList.add("is-snowing");
  snow.addEventListener("animationend", (event) => {
    if (event.target === snow) logo.classList.remove("is-snowing");
  });
  logo.addEventListener("mouseenter", play);
  play();
}

/* The sections of the home page appear softly when the reader comes to
   them: the title, then what is below it. It plays once, and what is
   on the screen at first does not move. Without JavaScript, or for a
   reader who asks for less motion, everything is simply there. */
const bands = document.querySelectorAll(".wx-home .wx-band > .wx-wrap");
if (
  bands.length &&
  "IntersectionObserver" in window &&
  !matchMedia("(prefers-reduced-motion: reduce)").matches
) {
  const STEP = 90; // Between two blocks that appear together, in ms.
  const show = (block) => {
    block.classList.add("wx-revealed");
    watcher.unobserve(block);
    // Its own effects, such as those under the mouse, come back.
    const end = 900 + parseFloat(block.style.transitionDelay || 0);
    setTimeout(() => {
      block.classList.remove("wx-reveal", "wx-revealed");
      block.style.transitionDelay = "";
    }, end);
  };
  const watcher = new IntersectionObserver(
    (seen) => {
      // On a phone, the cards beside the screen come with the first.
      const blocks = seen
        .filter(({ isIntersecting }) => isIntersecting)
        .flatMap(({ target }) =>
          target.matches("article")
            ? [...target.parentElement.querySelectorAll(".wx-reveal")]
            : [target],
        );
      [...new Set(blocks)].forEach((block, i) => {
        if (block.matches(".wx-revealed")) return;
        block.style.transitionDelay = `${Math.min(i, 5) * STEP}ms`;
        show(block);
      });
    },
    { rootMargin: "0px 0px -12% 0px" },
  );
  bands.forEach((band) => {
    [...band.children]
      .flatMap((block) =>
        block.matches(".wx-proofs, .wx-columns") ? [...block.children] : [block],
      )
      // Only what is still below the screen waits.
      .filter((block) => block.getBoundingClientRect().top > innerHeight)
      .forEach((block) => {
        block.classList.add("wx-reveal");
        watcher.observe(block);
      });
  });
  // The keyboard, a link to a place and the printer see everything.
  const showAll = () => document.querySelectorAll(".wx-reveal").forEach(show);
  document.addEventListener("focusin", ({ target }) => {
    const block = target.closest(".wx-reveal");
    if (block) show(block);
  });
  addEventListener("beforeprint", showAll);
  addEventListener("hashchange", showAll);
}
