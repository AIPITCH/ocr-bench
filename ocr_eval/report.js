const menu = document.getElementById("menu");
const contents = document.getElementById("contents");
menu.onclick = () => menu.setAttribute("aria-expanded", menu.getAttribute("aria-expanded") !== "true");
contents.onclick = () => menu.setAttribute("aria-expanded", "false");
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && menu.getAttribute("aria-expanded") === "true") {
    menu.setAttribute("aria-expanded", "false");
    menu.focus();
  }
});

const links = Array.from(contents.querySelectorAll("a"));
const sections = links.map(link => document.getElementById(decodeURIComponent(link.hash.slice(1))));
let active;
function highlightSection() {
  const atEnd = window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 1;
  const index = atEnd ? links.length - 1 : sections.findLastIndex(section => section.getBoundingClientRect().top <= 90);
  const link = links[index] || links[0];
  if (active === link) return;
  active?.removeAttribute("aria-current");
  active = link;
  active.setAttribute("aria-current", "location");
}
window.addEventListener("scroll", highlightSection, {passive: true});
highlightSection();

const collator = new Intl.Collator(undefined, {numeric: true});
function sortValue(cell) {
  const value = cell.dataset.v ?? cell.textContent;
  if (value === "-" || value === "") return null;
  if (/^-?\d+(\.\d+)?%?$/.test(value)) return parseFloat(value);
  return value;
}

function enableSorting(table, rows, refresh) {
  for (const header of table.tHead.rows[0].cells) {
    const button = document.createElement("button");
    button.append(...header.childNodes);
    header.append(button);
    button.onclick = () => {
      const ascending = header.getAttribute("aria-sort") !== "ascending";
      table.querySelector("[aria-sort]")?.removeAttribute("aria-sort");
      header.setAttribute("aria-sort", ascending ? "ascending" : "descending");
      const values = new Map(rows.map(row => [row, sortValue(row.cells[header.cellIndex])]));
      rows.sort((a, b) => {
        const x = values.get(a), y = values.get(b);
        if (x === null || y === null) return (x === null) - (y === null);
        const difference = typeof x === "number" && typeof y === "number" ? x - y : collator.compare(x, y);
        return ascending ? difference : -difference;
      });
      refresh();
    };
  }
}

for (const table of document.querySelectorAll("table.sortable")) {
  if (table.closest(".samples")) continue;
  const body = table.tBodies[0];
  const rows = Array.from(body.rows);
  enableSorting(table, rows, () => body.replaceChildren(...rows));
}

function setupSamples(section) {
  const samples = section.querySelector(".samples");
  const table = samples.querySelector("table");
  const body = table.tBodies[0];
  const rows = Array.from(body.rows);
  const model = samples.querySelector(".model");
  const status = samples.querySelector(".status");
  const search = samples.querySelector("input");
  const previous = samples.querySelector(".prev");
  const next = samples.querySelector(".next");
  const pageSize = 25;
  let matches = rows;
  let start = 0;

  function showPage(offset) {
    start = offset;
    const end = Math.min(start + pageSize, matches.length);
    body.replaceChildren(...matches.slice(start, end));
    table.parentElement.scrollTop = 0;
    previous.disabled = start === 0;
    next.disabled = end === matches.length;
    samples.querySelector("output").textContent = matches.length
      ? (start + 1) + "–" + end + " of " + matches.length + " samples"
      : "No matching samples";
  }

  function filter() {
    const query = search.value.trim().toLowerCase();
    matches = rows.filter(row => {
      const cells = row.cells;
      return (!model.value || cells[0].textContent === model.value)
        && (!status.value || cells[3].firstChild.textContent.trim() === status.value)
        && (!query || [cells[1], cells[cells.length - 2], cells[cells.length - 1]]
          .some(cell => cell.textContent.toLowerCase().includes(query)));
    });
    showPage(0);
  }

  function select(modelName, filename) {
    model.value = modelName;
    status.value = "";
    search.value = filename;
    filter();
    table.parentElement.scrollLeft = 0;
  }

  previous.onclick = () => showPage(start - pageSize);
  next.onclick = () => showPage(start + pageSize);
  samples.querySelector(".clear").onclick = () => select("", "");
  samples.querySelector(".filters").oninput = filter;
  enableSorting(table, rows, filter);
  showPage(0);

  for (const code of section.querySelectorAll(".ranking td code, .matrix td code")) {
    const button = document.createElement("button");
    const isModel = code.closest(".ranking") !== null;
    button.title = isModel ? "View samples for this model" : "View samples for this image";
    code.replaceWith(button);
    button.append(code);
    button.onclick = () => {
      const value = code.textContent;
      select(isModel ? value : "", isModel ? "" : value);
      samples.open = true;
      samples.querySelector("summary").focus({preventScroll: true});
      samples.scrollIntoView();
    };
  }
}
for (const section of document.querySelectorAll(".prompt")) setupSamples(section);
document.body.classList.add("interactive");
