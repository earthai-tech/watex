// Draw the pictures of SBC from its vector files:
//   node sbc/design/render.js
// It needs Playwright. The letters of splash.svg use DejaVu Sans.
const fs = require("fs");
const path = require("path");
const { chromium } = require("playwright");

const here = __dirname;
const app = path.join(here, "../src/sbc/pictures");
const setup = path.join(here, "../packaging/setup");
const site = path.join(here, "../../docs/source/_static/sbc");

const address = (name) =>
  "data:image/svg+xml;base64," +
  fs.readFileSync(path.join(here, name)).toString("base64");

// An .ico file holds one .png for each size.
function ico(images) {
  const head = Buffer.alloc(6 + 16 * images.length);
  head.writeUInt16LE(1, 2);
  head.writeUInt16LE(images.length, 4);
  let place = head.length;
  images.forEach(({ size, png }, i) => {
    const at = 6 + 16 * i;
    head.writeUInt8(size % 256, at);
    head.writeUInt8(size % 256, at + 1);
    head.writeUInt16LE(1, at + 4);
    head.writeUInt16LE(32, at + 6);
    head.writeUInt32LE(png.length, at + 8);
    head.writeUInt32LE(place, at + 12);
    place += png.length;
  });
  return Buffer.concat([head, ...images.map((i) => i.png)]);
}

(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage();
  const draw = async (width, height, html) => {
    await page.setViewportSize({ width, height });
    await page.setContent(
      `<style>*{margin:0}body{overflow:hidden}img{display:block}` +
        `</style>${html}`
    );
    await page.evaluate(() =>
      Promise.all([...document.images].map((i) => i.decode()))
    );
    return page.screenshot({ omitBackground: true });
  };
  const splash = address("splash.svg");
  const symbol = address("symbol.svg");
  const all = (src) => `<img src="${src}" style="width:100vw">`;

  fs.writeFileSync(
    path.join(app, "splash.png"),
    await draw(1440, 810, all(splash))
  );
  const images = [];
  for (const size of [16, 20, 24, 32, 48, 64, 128, 256]) {
    images.push({ size, png: await draw(size, size, all(symbol)) });
  }
  fs.writeFileSync(path.join(setup, "sbc.ico"), ico(images));
  // The logo of the site, also to give to others.
  fs.writeFileSync(path.join(site, "sbc-cube.ico"), ico(images));
  fs.writeFileSync(
    path.join(site, "sbc-cube.png"),
    await draw(1024, 1024, all(symbol))
  );
  fs.writeFileSync(
    path.join(site, "sbc-cube-logo.png"),
    await draw(1845, 768, all(address("logo.svg")))
  );
  for (const [from, to] of [
    ["symbol.svg", "sbc-cube.svg"],
    ["logo.svg", "sbc-cube-logo.svg"],
  ]) {
    fs.copyFileSync(path.join(here, from), path.join(site, to));
  }
  fs.copyFileSync(
    path.join(here, "symbol.svg"),
    path.join(app, "symbol.svg")
  );
  fs.writeFileSync(
    path.join(setup, "splash.png"),
    await draw(720, 405, all(splash))
  );
  fs.writeFileSync(
    path.join(setup, "small.png"),
    await draw(138, 138, all(symbol))
  );
  // The left side of the first and last pages: the block of ground.
  // Its words would be cut, so only that of the borehole stays.
  const bare = fs
    .readFileSync(path.join(here, "splash.svg"), "utf8")
    .replace(/<text(?![^<]*BOREHOLE)[^>]*>[^<]*<\/text>/g, "");
  const ground =
    "data:image/svg+xml;base64," +
    Buffer.from(bare).toString("base64");
  const side =
    `<div style="width:410px;height:785px;position:relative;` +
    `overflow:hidden;background:#eef1f5"><img src="${ground}" ` +
    `style="position:absolute;width:1180px;left:-600px;top:190px">` +
    `<div style="position:absolute;inset:0 0 auto;height:405px;` +
    `background:linear-gradient(#f3f4f6 97%,#f3f4f600)"></div>` +
    `<img src="${address("logo.svg")}" style="position:absolute;` +
    `width:330px;left:40px;top:90px"></div>`;
  fs.writeFileSync(
    path.join(setup, "side.png"),
    await draw(410, 785, side)
  );
  await browser.close();
})();
