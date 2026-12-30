/* What the search boxes of the changelog and of the FAQ share. */

// "Résistivité" answers to "resistivite".
export const plain = (text) =>
  text
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase();

// A short word is the start of a word: "ip" is not in "recipe". A long
// one can be inside, as "sounding" in "VerticalSounding".
export const pattern = (word) => {
  const root = word.length > 4 ? word.replace(/s$/, "") : word;
  const safe = root.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  return new RegExp(root.length > 3 ? safe : `(?<![a-z0-9])${safe}`, "g");
};

// The words that were found are marked, without a change in the page.
export const mark = (items, patterns) => {
  if (!CSS.highlights) return;
  CSS.highlights.delete("wx-found");
  if (!patterns.length) return;
  const found = new Highlight();
  items.forEach((item) => {
    const walk = document.createTreeWalker(item, NodeFilter.SHOW_TEXT);
    while (walk.nextNode()) {
      const node = walk.currentNode;
      if (node.parentElement.closest(".wx-badge, .wx-program")) continue;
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

// "/" goes to the search box, as on the API page.
export const focusWithSlash = (input) =>
  document.addEventListener("keydown", (event) => {
    if (event.key !== "/" || event.ctrlKey || event.metaKey) return;
    if (event.target.closest("input, textarea, select, dialog")) return;
    event.preventDefault();
    input.focus();
  });
