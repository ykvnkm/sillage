// sillage web interface. No framework, no build step: the page is served by the
// same FastAPI app that answers /predict, and every string from the API is placed
// with textContent, never as HTML.

const DEFAULT_QUERY = "ванилин";

const REFUSALS = {
  unknown_name: {
    title: "Не нашли вещество с таким названием.",
    body: "Попробуйте английское название или структуру в SMILES. Русские названия известны не для всех веществ; редкого названия может не быть и в PubChem.",
  },
  name_lookup_unavailable: {
    title: "Сейчас не получается проверить название.",
    body: "Справочник PubChem не ответил. Попробуйте ещё раз через минуту или вставьте структуру в SMILES.",
  },
  invalid_input: {
    title: "Эту строку не получается прочитать как структуру.",
    body: "Проверьте SMILES на опечатки, незакрытые циклы и скобки. Надёжнее всего скопировать строку из поля «Isomeric SMILES» на PubChem.",
  },
  multiple_components: {
    title: "Это соль или смесь, а не одна молекула.",
    body: "Модель читает отдельные молекулы. Соли почти не испаряются и поэтому редко пахнут; попробуйте нейтральное исходное соединение.",
  },
  inorganic: {
    title: "В молекуле нет углерода: это неорганика.",
    body: "Модель обучена только на органических душистых веществах. Любой ответ здесь был бы догадкой, выданной за знание.",
  },
  charged: {
    title: "У молекулы есть заряд.",
    body: "Ионы не летучи и до носа не долетают. Попробуйте нейтральную форму молекулы.",
  },
  unseen_element: {
    title: "Модель никогда не видела этот элемент.",
    body: "Ни в одной обучающей молекуле его не было, поэтому модель ничего не знает о том, как он меняет запах. На таких молекулах она ошибалась гораздо чаще, поэтому отказывается.",
  },
  weight_out_of_range: {
    title: "Масса вне диапазона, для которого модель отвечает.",
    body: "Молекулы тяжелее примерно 400 г/моль слишком плохо испаряются, чтобы долететь до носа. Модель отвечает для масс от 30 до 400 г/моль.",
  },
};

const GRADE_LABEL = {
  likely: "Очень вероятно",
  probable: "Вероятно",
  possible: "Возможно",
  unverified: "Без проверки",
};

const form = document.getElementById("query-form");
const input = document.getElementById("query");
const listbox = document.getElementById("suggestions");
const submit = document.getElementById("submit");
const result = document.getElementById("result");

let controller = null;

// ---- tiny DOM helper ---------------------------------------------------------

function h(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value == null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "style") node.setAttribute("style", value);
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat()) {
    if (child == null || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

function drawing(smiles, width, height, alt) {
  const src = `/depict?${new URLSearchParams({ smiles, width, height })}`;
  return h("img", { src, alt, width, height, loading: "lazy", decoding: "async" });
}

// C8H8O3 -> C<sub>8</sub>H<sub>8</sub>O<sub>3</sub>, built as nodes.
function formula(text) {
  const span = h("span", { class: "label__formula" });
  for (const part of text.match(/[A-Z][a-z]?|\d+|[^A-Za-z\d]+/g) || []) {
    span.append(/^\d+$/.test(part) ? h("sub", {}, part) : part);
  }
  return span;
}

// Rounded down, never to nearest: 0.846 is "probable", and showing it as 85% would
// put the number on the "likely" side of an edge the word sits below.
function capitalize(text) {
  return text ? text.charAt(0).toLocaleUpperCase("ru-RU") + text.slice(1) : text;
}

function percent(p) {
  return `${Math.floor(p * 100 + 1e-9)}%`;
}

const decimal = (value, digits) =>
  value.toLocaleString("ru-RU", { minimumFractionDigits: digits, maximumFractionDigits: digits });

// Grams per mole, not daltons: the number is the same, but "Да" on a Russian page
// reads as "yes", while г/моль is the unit everyone met in school chemistry.
function molarMass(weight) {
  return `${decimal(weight, 1)}\u00a0г/моль`;
}

// The API's `detail` is English and meant for logs; the page rebuilds it in Russian
// from the stable reason code, taking only the facts (elements, weight) from it.
function refusalDetail(refusal) {
  const detail = refusal.detail || "";
  switch (refusal.reason) {
    case "unseen_element": {
      const found = detail.match(/contains (.+), absent/);
      return found ? `Содержит ${found[1]}: таких атомов нет ни в одной обучающей молекуле.` : "Содержит элемент, которого нет в обучающих данных.";
    }
    case "weight_out_of_range": {
      const found = detail.match(/molecular weight (\d+)/);
      return found ? `Молекулярная масса ${found[1]}\u00a0г/моль, а модель отвечает для 30–400\u00a0г/моль.` : "Масса вне диапазона 30–400 г/моль.";
    }
    case "multiple_components":
      return "Несколько несвязанных частей: соль или смесь.";
    case "inorganic":
      return "В структуре нет ни одного атома углерода.";
    case "charged":
      return "У атомов в структуре есть формальный заряд.";
    case "unknown_name":
      return "Ни в справочнике известных молекул, ни в PubChem такого названия нет.";
    case "name_lookup_unavailable":
      return "PubChem не ответил вовремя.";
    default:
      if (/not a valid SMILES/.test(detail)) return "Химическая библиотека RDKit не смогла разобрать эту строку.";
      if (/at most|too long|characters long/.test(detail)) return "Строка длиннее 500 символов.";
      return "Пустая строка или запрос не прошёл проверку.";
  }
}

// ---- request -----------------------------------------------------------------

async function predict(query, { push = true } = {}) {
  query = query.trim();
  closeSuggestions();
  if (!query) {
    input.focus();
    return;
  }
  input.value = query;
  if (push) {
    const url = new URL(location.href);
    url.searchParams.delete("smiles");
    url.searchParams.set("q", query);
    history.pushState({ query }, "", url);
  }

  controller?.abort();
  controller = new AbortController();
  setBusy(true);

  try {
    // A note is asked before a molecule: whoever types "сандал" means the smell, not
    // the one material sold under that trade name.
    const note = noteByName(query);
    if (note) {
      const found = await fetch(`/notes/${encodeURIComponent(note)}`, { signal: controller.signal });
      if (found.ok) {
        render(renderNote(await found.json()));
        return;
      }
    }
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ query, neighbours: 5 }),
      signal: controller.signal,
    });
    const body = await response.json().catch(() => null);
    if (body && body.refused) render(renderRefusal(body));
    else if (response.ok && body) {
      render(renderReport(body));
      const mapSection = document.getElementById("odor-map");
      if (mapSection && body.map_position) OdorMapView.show(mapSection, body);
      else mapSection?.remove();
    }
    else render(renderProblem(`Сервис ответил кодом ${response.status}. Попробуйте ещё раз через минуту.`));
  } catch (error) {
    if (error.name === "AbortError") return;
    render(renderProblem("Не удалось связаться с сервисом. Проверьте соединение и попробуйте ещё раз."));
  } finally {
    setBusy(false);
  }
}

function setBusy(busy) {
  submit.setAttribute("aria-busy", String(busy));
  result.setAttribute("aria-busy", String(busy));
}

function render(content) {
  result.replaceChildren(...[content].flat());
  result.hidden = false;
  // One authored moment: the meters grow from zero once the label is on screen.
  result.dataset.state = "entering";
  requestAnimationFrame(() => requestAnimationFrame(() => (result.dataset.state = "shown")));
}

// ---- report ------------------------------------------------------------------

function nameHeading(report) {
  const names = report.names;
  if (!names) return null;
  // Lead with the name the user typed when it is an alias ("Iso-E super"), with the
  // directory's own name under it; otherwise lead with the directory's name.
  const matched = report.matched_name;
  const isAlias = matched && matched !== names.ru && matched !== names.en;
  const lead = capitalize(isAlias ? matched : names.display);
  const others = [isAlias ? names.display : null, names.ru && names.en ? names.en : null]
    .filter((n) => n && n !== lead)
    .map(capitalize);
  return h(
    "div",
    { class: "label__names" },
    h("h2", { class: "label__name" }, lead),
    others.length > 0 && h("p", { class: "label__aka", lang: "en" }, others.join(" · ")),
  );
}

function renderReport(report) {
  const m = report.molecule;
  const known = report.known;
  const knownSet = new Set(known ? known.descriptors : []);
  const structure = explainableStructure(m);

  const label = h(
    "article",
    { class: "label", "aria-label": "Молекула" },
    h(
      "div",
      { class: "label__band" },
      nameHeading(report),
      h("div", { class: "label__meta" }, formula(m.formula), h("span", { class: "label__weight" }, `масса ${molarMass(m.weight)}`)),
    ),
    structure.figure,
    h(
      "dl",
      { class: "label__rows" },
      h("div", {}, h("dt", {}, "SMILES"), h("dd", {}, h("code", { lang: "en" }, m.isomeric_smiles))),
      m.input_smiles !== m.isomeric_smiles &&
        h("div", {}, h("dt", {}, "Введено"), h("dd", {}, h("code", { lang: "en" }, m.input_smiles))),
      h("div", {}, h("dt", {}, "В данных"), h("dd", {}, knownLine(known))),
      report.names?.pubchem_url &&
        h(
          "div",
          {},
          h("dt", {}, "PubChem"),
          h("dd", {}, h("a", { href: report.names.pubchem_url, rel: "noopener", target: "_blank" }, `запись ${report.names.cid}`)),
        ),
    ),
    report.caveats.includes("stereo_discarded") &&
      h(
        "p",
        { class: "caveat", role: "note" },
        h("strong", {}, "Стереохимия не учтена. "),
        "Модель не различает зеркальные молекулы, поэтому обе формы получают этот же ответ.",
      ),
    report.caveats.includes("stereo_unreliable") &&
      h(
        "p",
        { class: "caveat", role: "note" },
        h("strong", {}, "Стереохимия учтена, но разница между изомерами ненадёжна. "),
        "Эксперты, на чьих описаниях училась модель, сами противоречиво описывают изомеры одной молекулы, поэтому сравнивать ответы для них не стоит.",
      ),
  );

  const predicted = report.predicted;
  const readout = h(
    "section",
    { class: "readout", "aria-labelledby": "readout-title" },
    h("h2", { id: "readout-title" }, "Предсказанный запах"),
    h(
      "p",
      { class: "readout__sub" },
      predicted.length
        ? "Ноты, которым модель даёт хотя бы один шанс из трёх; самые вероятные сверху. Нажмите на ноту, чтобы увидеть, какие атомы её дают."
        : "",
    ),
    predicted.length
      ? h("ol", { class: "notes" }, predicted.map((d, i) => noteRow(d, i, structure.explain)))
      : h("p", { class: "empty-note" }, "Ни одна нота не дотягивает до «возможно». Уверенного мнения об этой молекуле у модели нет."),
    predicted.length > 0 &&
      h(
        "p",
        { class: "legend", "aria-hidden": "true" },
        h("span", {}, h("i", { class: "legend__bar" }), "шанс, что эксперт назовёт ноту"),
        h("span", {}, h("i", { class: "legend__tick" }), "как часто её называют у любой молекулы"),
      ),
    report.unverified.length > 0 &&
      h(
        "div",
        { class: "subsection" },
        h("h3", {}, "Склоняется, но без проверки"),
        h("p", {}, "Ноты, слишком редкие в данных, чтобы измерить на них модель. Она склоняется к ним, но не может сказать, как часто права, поэтому числа нет."),
        h("ul", { class: "tags" }, report.unverified.map((d) => h("li", { class: "tag tag--unverified" }, noteName(d.descriptor)))),
      ),
    known && recordBlock(known, predicted, knownSet),
  );

  const neighbours = report.neighbours.length
    ? h(
        "section",
        { class: "neighbours", "aria-labelledby": "neighbours-title" },
        h("h2", { id: "neighbours-title" }, "Ближайшие известные молекулы"),
        h("p", {}, "Молекулы из датасета с самой похожей структурой и то, что записали для них эксперты. Похожая структура не гарантирует похожий запах; нажмите на карточку, чтобы увидеть предсказание для неё."),
        h("ul", { class: "neighbours__list" }, report.neighbours.map(specimen)),
      )
    : null;

  const map = h("section", { class: "odor-map", id: "odor-map", "aria-labelledby": "map-title" });

  return [label, readout, neighbours, map].filter(Boolean);
}

// The structure drawing, and the way to shade it by one note's atoms (journal E-021).
// The drawing and the explanation both use the isomeric SMILES, so atom i in one is
// atom i in the other.
function explainableStructure(m) {
  const alt = `Структура ${m.formula}`;
  const img = drawing(m.isomeric_smiles, 480, 360, alt);
  const caption = h("figcaption", { class: "structure__caption", hidden: true });
  const figure = h("figure", { class: "label__structure", id: "structure", "aria-live": "polite" }, img, caption);
  let shown = null;

  function reset() {
    img.src = drawing(m.isomeric_smiles, 480, 360, alt).src;
    img.alt = alt;
    caption.hidden = true;
    shown = null;
    for (const b of document.querySelectorAll(".note__explain")) b.setAttribute("aria-pressed", "false");
  }

  async function explain(descriptor, button) {
    if (shown === descriptor) return reset();
    for (const b of document.querySelectorAll(".note__explain")) b.setAttribute("aria-pressed", String(b === button));
    shown = descriptor;
    figure.classList.add("is-loading");
    try {
      const response = await fetch("/explain", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ smiles: m.isomeric_smiles, descriptor }),
      });
      if (!response.ok) throw new Error(String(response.status));
      const body = await response.json();
      if (shown !== descriptor) return; // another note was clicked meanwhile
      img.src = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(body.svg)}`;
      img.alt = `${alt}: атомы, которые дают ноту «${noteName(descriptor)}»`;
      caption.replaceChildren(
        h("strong", {}, `Откуда «${noteName(descriptor)}». `),
        h("span", { class: "swatch swatch--carries", "aria-hidden": "true" }),
        " атомы, которые дают ноту, ",
        h("span", { class: "swatch swatch--holds", "aria-hidden": "true" }),
        " которые её ослабляют; чем ярче, тем сильнее. Часть ответа модель выводит из молекулы целиком (размер, летучесть), и атомам она не приписывается. ",
        h("button", { type: "button", class: "link-button", onclick: reset }, "Убрать подсветку"),
      );
      caption.hidden = false;
      revealIfHidden(figure);
    } catch {
      if (shown === descriptor) {
        caption.replaceChildren("Не удалось получить объяснение. Попробуйте ещё раз.");
        caption.hidden = false;
      }
    } finally {
      figure.classList.remove("is-loading");
    }
  }

  return { figure, explain };
}

// On a phone the drawing sits a screen above the notes: shading it out of sight would
// look like nothing happened.
function revealIfHidden(element) {
  const box = element.getBoundingClientRect();
  if (box.top >= 0 && box.bottom <= window.innerHeight) return;
  // Instant, not smooth: a jump is what reduced motion asks for anyway, and smooth
  // scrolling silently does nothing in some embedded browsers.
  element.scrollIntoView({ block: "center" });
}

function knownLine(known) {
  if (!known) return "Нет: это настоящее предсказание.";
  return known.seen_in_training ? "Есть, и модель на ней обучалась" : "Есть, но в обучение не входила";
}

function noteRow(d, index, explain) {
  const grade = d.confidence;
  return h(
    "li",
    { class: "note" },
    h(
      "button",
      {
        type: "button",
        class: "note__name note__explain",
        "aria-pressed": "false",
        "aria-controls": "structure",
        title: "Показать атомы, которые дают эту ноту",
        onclick: (event) => explain(d.descriptor, event.currentTarget),
      },
      noteName(d.descriptor),
    ),
    h("span", { class: `grade grade--${grade}` }, GRADE_LABEL[grade] || grade),
    h(
      "span",
      {
        class: "meter",
        role: "img",
        "aria-label": `шанс ${percent(d.probability)}; у всех молекул встречается в ${percent(d.base_rate)}`,
        style: `--i: ${index}`,
      },
      h("span", { class: `meter__fill grade-fill--${grade}`, style: `--p: ${d.probability}; --i: ${index}` }),
      h("span", { class: "meter__base", style: `--b: ${d.base_rate}` }),
    ),
    h("span", { class: "note__pct" }, percent(d.probability)),
  );
}

function recordBlock(known, predicted, knownSet) {
  const predictedSet = new Set(predicted.map((d) => d.descriptor));
  const hits = known.descriptors.filter((d) => predictedSet.has(d)).length;
  return h(
    "section",
    { class: "record", "aria-labelledby": "record-title" },
    h("h3", { id: "record-title" }, "Что записали эксперты", h("span", { class: "record__source" }, "запись из датасета, не предсказание")),
    known.descriptors.length
      ? h(
          "ul",
          { class: "tags" },
          known.descriptors.map((d) =>
            h("li", { class: `tag${predictedSet.has(d) ? " tag--match" : ""}`, title: predictedSet.has(d) ? "Тоже предсказано" : null }, noteName(d)),
          ),
        )
      : h("p", { class: "record__note" }, "Записана без описаний запаха."),
    h(
      "p",
      { class: "record__note" },
      `${hits} из ${known.descriptors.length} записанных нот тоже предсказаны (обведены). `,
      known.seen_in_training
        ? h("strong", {}, "Модель обучалась на этой молекуле, поэтому совпадение здесь — память, а не доказательство умения.")
        : "При обучении модель эту молекулу не видела, так что совпадение здесь — честная проверка.",
    ),
  );
}

function specimen(n) {
  const notes = n.descriptors.length ? n.descriptors.slice(0, 5).map(noteName).join(", ") : "описаний нет";
  return h(
    "li",
    {},
    h(
      "button",
      {
        type: "button",
        class: "specimen",
        "aria-label": `Предсказать для ${n.names?.display || n.smiles}: ${n.similarity != null ? `сходство ${percent(n.similarity)}, ` : ""}эксперты: ${notes}`,
        onclick: () => {
          predict(n.names?.display || n.smiles);
          document.getElementById("query-title").scrollIntoView({ behavior: "smooth" });
        },
      },
      n.similarity != null && h("span", { class: "specimen__band" }, h("strong", {}, percent(n.similarity)), "сходство"),
      h("span", { class: "specimen__structure" }, drawing(n.smiles, 300, 225, "")),
      n.names?.display && h("span", { class: "specimen__name" }, capitalize(n.names.display)),
      h("code", { class: "specimen__smiles", lang: "en" }, n.smiles),
      h("span", { class: "specimen__notes" }, notes),
    ),
  );
}

// ---- a note instead of a molecule ---------------------------------------------

function renderNote(note) {
  const name = noteName(note.descriptor);
  return h(
    "section",
    { class: "neighbours", "aria-labelledby": "note-title" },
    h("h2", { id: "note-title" }, `«${capitalize(name)}» — это нота, а не молекула`),
    h(
      "p",
      {},
      `Одну и ту же ноту дают разные вещества. Эксперты записали её у ${note.total} молекул из датасета; ниже ${note.molecules.length} из них: сначала самые известные вещества, среди них первыми те, в чьём описании нота занимает больше всего места. Это записи экспертов, не предсказания; нажмите на карточку, чтобы увидеть, что о молекуле скажет модель.`,
    ),
    h("ul", { class: "neighbours__list" }, note.molecules.map(specimen)),
  );
}

// ---- refusal and problems ----------------------------------------------------

function renderRefusal(refusal) {
  const copy = REFUSALS[refusal.reason] || { title: "Модель отказывается отвечать.", body: "" };
  const m = refusal.molecule;
  return h(
    "div",
    { class: "refusal" },
    h(
      "section",
      { class: "refusal__card", "aria-labelledby": "refusal-title" },
      h("span", { class: "stamp" }, "Без ответа"),
      h("h2", { id: "refusal-title" }, copy.title),
      h("p", {}, copy.body),
      h("p", { class: "refusal__detail" }, refusalDetail(refusal)),
    ),
    m &&
      h(
        "article",
        { class: "label", "aria-label": "Молекула" },
        h(
          "div",
          { class: "label__band" },
          h("div", { class: "label__meta" }, formula(m.formula), h("span", { class: "label__weight" }, `масса ${molarMass(m.weight)}`)),
        ),
        h("figure", { class: "label__structure" }, drawing(m.smiles, 480, 360, `Структура ${m.formula}`)),
      ),
  );
}

function renderProblem(message) {
  return h("p", { class: "problem", role: "alert" }, message);
}

// ---- model facts -------------------------------------------------------------

// "на 1 молекуле", "на 21 молекуле", but "на 5 021 молекуле" and "на 3 824 молекулах".
function onMolecules(n) {
  return n % 10 === 1 && n % 100 !== 11 ? "молекуле" : "молекулах";
}

async function loadModelFacts() {
  try {
    const response = await fetch("/model");
    if (!response.ok) return;
    const model = await response.json();
    const ap = model.metrics.macro_average_precision;
    const floor = model.floor.macro_average_precision;
    const facts = {
      name: model.name,
      trained_on: `${model.trained_on.toLocaleString("ru-RU")} ${onMolecules(model.trained_on)}`,
      quality: `macro AP ${decimal(ap, 3)} против ${decimal(floor, 3)} у угадывания по частотам: в ${decimal(ap / floor, 1)} раза лучше`,
    };
    for (const [key, value] of Object.entries(facts)) {
      const node = document.querySelector(`[data-fact="${key}"]`);
      if (node) node.textContent = value;
    }
    document.getElementById("unverified-count").textContent = model.unverified.length;
    // Models trained since E-021 carry the check for every band; older ones only for
    // the top, and the page's own numbers stand for them.
    for (const band of ["likely", "probable", "possible"]) {
      for (const side of ["promised", "observed"]) {
        const value = model.metrics[`calibration_${band}_${side}`];
        const node = document.querySelector(`[data-calibration="${band}-${side}"]`);
        if (node && value != null && model.metrics[`calibration_${band}_cells`] != null) node.textContent = percent(value);
      }
    }
  } catch {
    // The static text in the page is already correct for the shipped model.
  }
}

// ---- suggestions -------------------------------------------------------------
// A combobox in the WAI-ARIA pattern: focus stays in the input, arrow keys move an
// active option announced through aria-activedescendant, Enter takes it, Escape closes.

let suggestions = [];
let active = -1;
let suggestSeq = 0;
let suggestTimer = null;

async function updateSuggestions() {
  const text = input.value.trim();
  const seq = ++suggestSeq;
  if (text.length < 2) return closeSuggestions();
  try {
    const response = await fetch(`/suggest?${new URLSearchParams({ q: text, limit: 8 })}`);
    const items = response.ok ? await response.json() : [];
    if (seq !== suggestSeq) return; // a newer keystroke already asked
    showSuggestions(items);
  } catch {
    closeSuggestions();
  }
}

function showSuggestions(items) {
  suggestions = items;
  active = -1;
  if (!items.length) return closeSuggestions();
  listbox.replaceChildren(
    ...items.map((item, i) =>
      h(
        "li",
        {
          id: `suggestion-${i}`,
          role: "option",
          class: "suggestions__option",
          "aria-selected": "false",
          onmousedown: (event) => event.preventDefault(), // keep focus in the input
          onclick: () => predict(item.name),
        },
        h("span", { class: "suggestions__name" }, capitalize(item.name)),
        item.matched !== item.name && h("span", { class: "suggestions__matched", lang: "en" }, item.matched),
      ),
    ),
  );
  listbox.hidden = false;
  input.setAttribute("aria-expanded", "true");
}

function closeSuggestions() {
  suggestSeq++;
  suggestions = [];
  active = -1;
  listbox.hidden = true;
  listbox.replaceChildren();
  input.setAttribute("aria-expanded", "false");
  input.removeAttribute("aria-activedescendant");
}

function moveActive(step) {
  if (!suggestions.length) return;
  active = (active + step + suggestions.length) % suggestions.length;
  listbox.querySelectorAll('[role="option"]').forEach((option, i) => {
    option.setAttribute("aria-selected", String(i === active));
    if (i === active) option.scrollIntoView({ block: "nearest" });
  });
  input.setAttribute("aria-activedescendant", `suggestion-${active}`);
}

input.addEventListener("input", () => {
  clearTimeout(suggestTimer);
  suggestTimer = setTimeout(updateSuggestions, 120);
});

input.addEventListener("keydown", (event) => {
  if (event.key === "ArrowDown") {
    event.preventDefault();
    if (listbox.hidden) updateSuggestions();
    else moveActive(1);
  } else if (event.key === "ArrowUp") {
    event.preventDefault();
    moveActive(-1);
  } else if (event.key === "Escape") {
    closeSuggestions();
  } else if (event.key === "Enter" && active >= 0) {
    event.preventDefault();
    predict(suggestions[active].name);
  }
});

input.addEventListener("blur", () => setTimeout(closeSuggestions, 100));

// ---- two mixtures --------------------------------------------------------------

const compareForm = document.getElementById("compare-form");
const compareFirst = document.getElementById("compare-first");
const compareSecond = document.getElementById("compare-second");
const compareSubmit = document.getElementById("compare-submit");
const compareResult = document.getElementById("compare-result");
let compareController = null;

const lines = (text) => text.split("\n").map((line) => line.trim()).filter(Boolean);

// Floored like every number on the page: 0.489 is "0,48", never rounded up past it.
const floored = (value) => decimal(Math.floor(value * 100 + 1e-9) / 100, 2);
// An error is rounded the other way: 0.1377 is "±0,14", never shown smaller than it is.
const ceiled = (value) => decimal(Math.ceil(value * 100 - 1e-9) / 100, 2);

async function compareMixtures() {
  const first = lines(compareFirst.value);
  const second = lines(compareSecond.value);
  if (!first.length || !second.length) {
    showComparison(renderProblem("Впишите хотя бы по одной молекуле в каждую смесь."));
    return;
  }
  compareController?.abort();
  compareController = new AbortController();
  compareSubmit.setAttribute("aria-busy", "true");
  compareResult.setAttribute("aria-busy", "true");
  try {
    const response = await fetch("/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ first, second }),
      signal: compareController.signal,
    });
    if (response.status === 404) {
      showComparison(renderProblem("Эта версия модели не умеет сравнивать смеси."));
      return;
    }
    const body = await response.json();
    showComparison(body.refused ? renderMixtureRefusal(body) : renderComparison(body));
  } catch (error) {
    if (error.name === "AbortError") return;
    showComparison(renderProblem("Сервис не ответил. Попробуйте ещё раз."));
  } finally {
    compareSubmit.setAttribute("aria-busy", "false");
    compareResult.setAttribute("aria-busy", "false");
  }
}

function showComparison(content) {
  compareResult.replaceChildren(content);
  compareResult.hidden = false;
}

function renderMixtureRefusal(refusal) {
  if (refusal.reason === "no_usable_molecule") {
    const which = /first/.test(refusal.detail) ? "первой" : "второй";
    return renderProblem(
      `В ${which} смеси не осталось ни одной молекулы, для которой модель отвечает. ` +
        "Проверьте названия или замените отказанные молекулы.",
    );
  }
  if (/limit is/.test(refusal.detail)) return renderProblem("В одной смеси больше 50 молекул: это предел.");
  return renderProblem("Каждая смесь должна содержать хотя бы одну молекулу.");
}

function renderComparison(c) {
  const verdict = c.identical
    ? h(
        "div",
        { class: "verdict" },
        h("p", { class: "verdict__number" }, h("strong", {}, "Одинаковые")),
        h("p", {}, "В обеих смесях одни и те же молекулы, поэтому и запах один. Модель здесь не нужна."),
      )
    : h(
        "div",
        { class: "verdict" },
        h("p", { class: "verdict__number" }, h("strong", {}, floored(c.distance)), h("span", {}, "из 1")),
        h("div", { class: "meter", "aria-hidden": "true" }, h("span", { class: "meter__fill", style: `--p: ${c.distance}` })),
        h("div", { class: "verdict__scale", "aria-hidden": "true" }, h("span", {}, "одинаково"), h("span", {}, "совсем по-разному")),
        h(
          "p",
          {},
          `Из пар смесей, которые сравнивали люди, ${percent(c.more_distant_share)} они сочли более разными, чем эту.`,
        ),
        h(
          "p",
          { class: "verdict__error" },
          `Типичная ошибка ±${ceiled(c.typical_error)} — почти столько же, сколько разброс оценок самих людей. ` +
            "Число годится, чтобы расставить несколько пар по порядку, а не как точная мера для одной.",
        ),
      );
  return h("div", {}, verdict, h("div", { class: "mixtures" }, mixtureList("Первая смесь", c.first), mixtureList("Вторая смесь", c.second)));
}

function mixtureList(title, components) {
  return h(
    "section",
    { "aria-label": title },
    h("h3", {}, title),
    h(
      "ul",
      {},
      components.map((c) => {
        const name = c.names?.display || c.query;
        const note = c.refusal
          ? `не учтена: ${(REFUSALS[c.refusal.reason]?.title || "модель отказалась").replace(/\.$/, "").toLocaleLowerCase("ru-RU")}`
          : c.repeated
            ? "уже есть в этой смеси, учтена один раз"
            : null;
        return h(
          "li",
          { class: c.refusal ? "is-left-out" : c.repeated ? "is-repeated" : null },
          h("span", { class: "mixtures__name" }, capitalize(name)),
          c.molecule && h("span", { class: "mixtures__formula" }, formula(c.molecule.formula)),
          note && h("small", {}, note),
        );
      }),
    ),
  );
}

compareForm.addEventListener("submit", (event) => {
  event.preventDefault();
  compareMixtures();
});

document.querySelectorAll(".chip[data-first]").forEach((chip) =>
  chip.addEventListener("click", () => {
    compareFirst.value = chip.dataset.first;
    compareSecond.value = chip.dataset.second;
    compareMixtures();
  }),
);

// ---- wiring ------------------------------------------------------------------

form.addEventListener("submit", (event) => {
  event.preventDefault();
  predict(input.value);
});

document.querySelectorAll(".chip[data-query]").forEach((chip) =>
  chip.addEventListener("click", () => predict(chip.dataset.query)),
);

window.addEventListener("popstate", () => {
  const query = queryFromUrl();
  if (query) predict(query, { push: false });
});

loadModelFacts();
// ?q= since step 2.7; ?smiles= links shared before it keep working.
function queryFromUrl() {
  const params = new URL(location.href).searchParams;
  return params.get("q") || params.get("smiles");
}

predict(queryFromUrl() || DEFAULT_QUERY, { push: false });
