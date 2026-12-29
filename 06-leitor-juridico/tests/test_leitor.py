import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

RAIZ = Path(__file__).parents[1]
sys.path.insert(0, str(RAIZ))
import app
from ner import dados, modelo, padroes, pdf, relatorio

EXEMPLO = (RAIZ / "exemplos" / "decisao_ficticia.pdf").read_bytes()


@pytest.fixture(scope="module")
def crf():
    """CRF minúsculo, treinado na hora: os testes não dependem de baixar o corpus."""
    frases = [
        (["Apelante", ":", "Mariana", "Lopes"], ["O", "O", "B-PESSOA", "I-PESSOA"]),
        (["Conforme", "a", "Lei", "nº", "8.078/90"], ["O", "O", "B-LEGISLACAO", "I-LEGISLACAO", "I-LEGISLACAO"]),
        (["O", "recurso", "merece", "provimento"], ["O"] * 4),
    ]
    return modelo.treinar(frases * 5)


def test_le_corpus_e_remove_repetidas(tmp_path):
    (tmp_path / "c.txt").write_text("Ana B-pessoa\nfoi O\n\nAna B-PESSOA\nfoi O\n\nfim O", encoding="utf-8")
    sentencas = dados.ler(tmp_path / "c.txt")
    assert len(sentencas) == 3 and sentencas[0][1] == ["B-PESSOA", "O"]
    assert len(dados.sem_repetidas(sentencas)) == 2


def test_junta_iob():
    e = modelo.juntar_iob(["B-A", "I-A", "B-A", "O", "I-B"], [0.9, 0.5, 0.8, 1, 0.7])
    assert [(x.tipo, x.inicio, x.fim, x.confianca) for x in e] == [("A", 0, 2, 0.5), ("A", 2, 3, 0.8), ("B", 4, 5, 0.7)]


def test_sentencas_respeitam_abreviacoes():
    texto = "Nos termos do art. 14 da Lei nº 8.078/90. O Dr. Silva recorreu."
    sentencas = pdf.separar_sentencas(texto)
    assert len(sentencas) == 2
    palavras = [t.texto for t in sentencas[0]]
    assert "8.078/90" in palavras and palavras[-1] == "."
    assert all(texto[t.inicio : t.fim] == t.texto for s in sentencas for t in s)


def test_limpar_junta_palavra_cortada():
    assert pdf.limpar("a senten-\nça foi\nmantida") == "a sentença foi mantida"


def test_digito_verificador_do_cnj():
    assert padroes.processo_valido("1000123-40.2021.8.26.0100")
    assert not padroes.processo_valido("1000123-41.2021.8.26.0100")


@pytest.mark.parametrize("conteudo", [b"nao sou pdf", b"%PDF-1.4 quebrado"])
def test_arquivo_invalido_vira_mensagem(conteudo):
    with pytest.raises(pdf.ErroPDF):
        pdf.ler_paginas(conteudo)


def test_relatorio_do_exemplo(crf):
    r = relatorio.analisar(EXEMPLO, crf)
    assert r["padroes"]["processos"] == [{"numero": "1000123-40.2021.8.26.0100", "valido": True}]
    assert "R$ 10.000,00" in r["padroes"]["valores"]
    assert r["padroes"]["datas"] == ["12/03/2022", "05/11/2020"]
    mariana = next(e for e in r["entidades"] if e["texto"].startswith("Mariana"))
    assert mariana["mencoes"] == 3 and mariana["paginas"] == [1]


def test_pagina_e_api(crf, monkeypatch):
    monkeypatch.setattr(app, "carregar_modelo", lambda dominio: crf)
    cliente = TestClient(app.app)
    assert "Leitor jurídico" in cliente.get("/").text
    ok = cliente.post("/api/analisar", files={"arquivo": ("a.pdf", EXEMPLO)}, data={"dominio": "judicial"})
    assert ok.status_code == 200 and ok.json()["entidades"]
    assert cliente.post("/api/analisar", files={"arquivo": ("a.pdf", b"oi")}).status_code == 422
    monkeypatch.setattr(app, "MAX_BYTES", 10)
    assert cliente.post("/api/analisar", files={"arquivo": ("a.pdf", EXEMPLO)}).status_code == 413
