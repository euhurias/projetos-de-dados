// Todo texto vindo do PDF entra com textContent: um PDF malicioso não consegue injetar HTML na página.
const $ = id => document.getElementById(id);
const novo = (tag, texto = "", classe = "") => Object.assign(document.createElement(tag), { textContent: texto, className: classe });
const pct = v => Math.round(v * 100) + "%";
let dados = null, cores = {};

const entrada = $("arquivo"), area = $("soltar");
const mostrarNome = () => { $("nome-arquivo").textContent = entrada.files[0]?.name ?? "Escolha ou arraste um PDF"; };
entrada.addEventListener("change", mostrarNome);
for (const evento of ["dragover", "dragleave", "drop"])
  area.addEventListener(evento, e => { e.preventDefault(); area.classList.toggle("ativo", evento === "dragover"); });
area.addEventListener("drop", e => { if (e.dataTransfer.files.length) { entrada.files = e.dataTransfer.files; mostrarNome(); } });

function mensagem(texto, erro = false) {
  $("mensagem").textContent = texto;
  $("mensagem").classList.toggle("erro", erro);
}

$("formulario").addEventListener("submit", async e => {
  e.preventDefault();
  const corpo = new FormData();
  corpo.append("arquivo", entrada.files[0]);
  corpo.append("dominio", $("dominio").value);
  $("enviar").disabled = true;
  mensagem("Lendo o PDF e procurando entidades…");
  try {
    const resposta = await fetch("/api/analisar", { method: "POST", body: corpo });
    const conteudo = await resposta.json().catch(() => ({}));
    if (!resposta.ok) throw new Error(typeof conteudo.detail === "string" ? conteudo.detail : "Não foi possível analisar o arquivo.");
    dados = conteudo;
    desenhar();
    mensagem("");
  } catch (erro) {
    $("resultado").hidden = true;
    mensagem(erro instanceof TypeError ? "Sem conexão com o servidor. Tente de novo." : erro.message, true);
  } finally {
    $("enviar").disabled = false;
  }
});

const nomeTipo = t => dados.tipos[t] ?? t;
function comPonto(tipo, texto) {
  const span = novo("span"), ponto = novo("i", "", "ponto");
  ponto.style.setProperty("--cor", cores[tipo]);
  span.append(ponto, texto);
  return span;
}
function linha(...celulas) {
  const tr = novo("tr");
  for (const c of celulas) { const td = novo("td"); td.append(c); tr.append(td); }
  return tr;
}

function desenhar() {
  const tipos = Object.keys(dados.por_tipo);
  // A cor pertence ao tipo (ordem alfabética), e não à posição no ranking.
  cores = Object.fromEntries([...tipos].sort().map((t, i) => [t, `var(--c${i + 1})`]));

  $("resumo").replaceChildren(...dados.resumo.map(f => novo("p", f)));
  const q = dados.qualidade;
  $("qualidade").textContent = `Modelo CRF treinado com ${dados.corpus}.` +
    (q ? ` F1 de ${q.f1_medio.toFixed(2).replace(".", ",")} em textos que ele não viu: confira antes de usar.` : "");

  const maior = Math.max(1, ...Object.values(dados.por_tipo));
  $("barras").replaceChildren(...tipos.map(t => {
    const l = novo("div", "", "barra"), trilho = novo("div"), barra = novo("i");
    barra.style.width = `${dados.por_tipo[t] / maior * 85}%`;
    const f1 = q?.por_tipo[t]?.f1;
    l.title = `${nomeTipo(t)}: ${dados.por_tipo[t]}` + (f1 === undefined ? "" : ` (F1 do modelo neste tipo: ${f1.toFixed(2)})`);
    trilho.append(barra, String(dados.por_tipo[t]));
    l.append(novo("span", nomeTipo(t)), trilho);
    return l;
  }));

  const { processos, valores, datas } = dados.padroes;
  $("secao-padroes").hidden = !processos.length && !valores.length && !datas.length;
  $("padroes").replaceChildren(
    ...processos.map(p => novo("li", `Processo ${p.numero} (${p.valido ? "dígito verificador correto" : "dígito verificador não confere"})`)),
    ...(valores.length ? [novo("li", `Valores: ${valores.join("; ")}`)] : []),
    ...(datas.length ? [novo("li", `Datas numéricas: ${datas.join("; ")}`)] : []));

  $("filtro").replaceChildren(new Option("todos os tipos", ""), new Option("só o que precisa de revisão", "revisar"), ...tipos.map(t => new Option(nomeTipo(t), t)));
  desenharTabela();

  $("secao-relacoes").hidden = !dados.relacoes.length;
  $("relacoes").replaceChildren(...dados.relacoes.map(r => linha(comPonto(r.tipo_a, r.a), comPonto(r.tipo_b, r.b), String(r.vezes))));

  $("legenda").replaceChildren(...tipos.map(t => comPonto(t, nomeTipo(t))));
  $("texto").replaceChildren(...dados.paginas.flatMap(p => {
    // O Python conta caracteres; o JavaScript conta unidades UTF-16. Array.from alinha os dois.
    const letras = Array.from(p.texto), paragrafo = novo("p");
    let cursor = 0;
    for (const m of p.marcas) {
      const marca = novo("mark", letras.slice(m.inicio, m.fim).join(""));
      marca.style.setProperty("--cor", cores[m.tipo]);
      marca.title = `${nomeTipo(m.tipo)} · confiança ${pct(m.confianca)}`;
      paragrafo.append(letras.slice(cursor, m.inicio).join(""), marca);
      cursor = m.fim;
    }
    paragrafo.append(letras.slice(cursor).join(""));
    return [novo("h3", `Página ${p.numero}`), paragrafo];
  }));
  $("resultado").hidden = false;
  $("resultado").scrollIntoView({ behavior: "smooth" });
}

function desenharTabela() {
  const filtro = $("filtro").value;
  const lista = dados.entidades.filter(e => !filtro || (filtro === "revisar" ? e.revisar : e.tipo === filtro));
  $("entidades").replaceChildren(...lista.map(e => linha(e.texto, comPonto(e.tipo, nomeTipo(e.tipo)), String(e.mencoes), e.paginas.join(", "), pct(e.confianca) + (e.revisar ? " · revisar" : ""))));
}
$("filtro").addEventListener("change", desenharTabela);

function baixar(nome, tipo, conteudo) {
  const link = Object.assign(document.createElement("a"), { download: nome, href: URL.createObjectURL(new Blob([conteudo], { type: tipo })) });
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}
$("csv").addEventListener("click", () => {
  // Células que começam com = + - @ seriam executadas como fórmula pelo Excel; o apóstrofo evita isso.
  const celula = v => `"${String(v).replace(/^([=+\-@])/, "'$1").replaceAll('"', '""')}"`;
  const linhas = [["entidade", "tipo", "mencoes", "paginas", "confianca", "revisar"],
    ...dados.entidades.map(e => [e.texto, e.tipo, e.mencoes, e.paginas.join(" "), e.confianca, e.revisar ? "sim" : "não"])];
  baixar("entidades.csv", "text/csv", "\ufeff" + linhas.map(l => l.map(celula).join(";")).join("\r\n"));
});
$("json").addEventListener("click", () => baixar("entidades.json", "application/json", JSON.stringify(dados, null, 2)));
$("imprimir").addEventListener("click", () => window.print());
