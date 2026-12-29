// Gráfico de linha em SVG puro: eixo, linha-guia e dica ao passar o mouse.
// series: [{nome, cor, pontos: [["2026-01-01", 5.1], ...]}] — as datas devem ser as mesmas.
function desenharGrafico(alvo, series, unidade, casas = 2) {
  const L = 720, A = 240, m = { e: 58, d: 16, c: 12, b: 26 };
  const NS = "http://www.w3.org/2000/svg";
  const criar = (tag, attrs, pai) => {
    const el = document.createElementNS(NS, tag);
    for (const k in attrs) el.setAttribute(k, attrs[k]);
    pai.appendChild(el);
    return el;
  };
  const numero = v => v.toLocaleString("pt-BR", { minimumFractionDigits: casas, maximumFractionDigits: casas });
  const dataBR = d => d.slice(0, 10).split("-").reverse().join("/") + (d.length > 10 ? " " + d.slice(11, 16) : "");

  const datas = series[0].pontos.map(p => p[0]);
  const valores = series.flatMap(s => s.pontos.map(p => p[1])).filter(v => v !== null);
  const min = Math.min(...valores), max = Math.max(...valores);
  // Passo "redondo" (1, 2, 5 x 10^n) para os rótulos do eixo.
  const bruto = (max - min || Math.abs(max) || 1) / 4, base = 10 ** Math.floor(Math.log10(bruto));
  const passo = [1, 2, 5, 10].map(f => f * base).find(p => p >= bruto);
  const y0 = Math.floor(min / passo) * passo, y1 = Math.max(Math.ceil(max / passo) * passo, y0 + passo);
  const x = i => m.e + (i / Math.max(datas.length - 1, 1)) * (L - m.e - m.d);
  const y = v => A - m.b - ((v - y0) / (y1 - y0)) * (A - m.c - m.b);

  const svg = criar("svg", { viewBox: `0 0 ${L} ${A}`, role: "img", tabindex: 0 }, alvo);
  svg.setAttribute("aria-label", series.map(s => s.nome).join(" e "));
  const casasEixo = Math.max(0, -Math.floor(Math.log10(passo) + 1e-9));
  for (let v = y0; v <= y1 + passo / 2; v += passo) {
    criar("line", { x1: m.e, x2: L - m.d, y1: y(v), y2: y(v), class: "grade" }, svg);
    criar("text", { x: m.e - 8, y: y(v) + 4, "text-anchor": "end" }, svg).textContent =
      v.toLocaleString("pt-BR", { minimumFractionDigits: casasEixo, maximumFractionDigits: casasEixo });
  }
  [0, 0.5, 1].forEach((f, k) => {
    const i = Math.round(f * (datas.length - 1));
    criar("text", { x: x(i), y: A - 6, "text-anchor": ["start", "middle", "end"][k] }, svg).textContent = dataBR(datas[i]);
  });
  for (const s of series) {
    let d = "", caneta = false;
    s.pontos.forEach(([, v], i) => {
      if (v === null) { caneta = false; return; }
      d += `${caneta ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`;
      caneta = true;
    });
    criar("path", { d, class: "linha", style: `stroke:${s.cor}` }, svg);
  }

  const guia = criar("line", { y1: m.c, y2: A - m.b, class: "guia", visibility: "hidden" }, svg);
  const dica = alvo.appendChild(Object.assign(document.createElement("div"), { className: "dica", hidden: true }));
  let atual = datas.length - 1;
  const mostrar = i => {
    atual = Math.min(Math.max(i, 0), datas.length - 1);
    guia.setAttribute("x1", x(atual)); guia.setAttribute("x2", x(atual)); guia.setAttribute("visibility", "visible");
    dica.replaceChildren(document.createTextNode(dataBR(datas[atual])));
    for (const s of series) {
      const v = s.pontos[atual][1];
      if (v === null) continue;
      const linha = dica.appendChild(document.createElement("div"));
      const marca = linha.appendChild(document.createElement("i"));
      marca.style.background = s.cor;
      linha.appendChild(document.createElement("b")).textContent = `${numero(v)} ${unidade}`;
      linha.append(` ${s.nome}`);
    }
    dica.hidden = false;
    const fracao = x(atual) / L;
    dica.style.left = `${fracao * 100}%`;
    dica.style.transform = `translateX(${fracao > 0.5 ? "calc(-100% - 10px)" : "10px"})`;
  };
  const esconder = () => { dica.hidden = true; guia.setAttribute("visibility", "hidden"); };
  svg.addEventListener("pointermove", e => {
    const r = svg.getBoundingClientRect(), px = ((e.clientX - r.left) / r.width) * L;
    mostrar(Math.round(((px - m.e) / (L - m.e - m.d)) * (datas.length - 1)));
  });
  svg.addEventListener("pointerleave", esconder);
  svg.addEventListener("focus", () => mostrar(atual));
  svg.addEventListener("blur", esconder);
  svg.addEventListener("keydown", e => {
    if (e.key === "ArrowLeft") mostrar(atual - 1);
    if (e.key === "ArrowRight") mostrar(atual + 1);
  });
}
