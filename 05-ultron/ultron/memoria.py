"""MEMÓRIA: modelos treinados, previsões e o motivo de cada decisão, em SQLite."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import joblib

ESQUEMA = """
CREATE TABLE IF NOT EXISTS modelos (
    versao INTEGER PRIMARY KEY AUTOINCREMENT,
    treinado_ate TEXT NOT NULL, erro_referencia REAL NOT NULL, campeao INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS decisoes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    referencia TEXT NOT NULL, acao TEXT NOT NULL, motivo TEXT NOT NULL, detalhes TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS previsoes (
    subsistema TEXT NOT NULL, instante TEXT NOT NULL, mw REAL NOT NULL, versao INTEGER NOT NULL,
    PRIMARY KEY (subsistema, instante)
);
"""


class Memoria:
    def __init__(self, pasta: Path):
        self.pasta = pasta
        (pasta / "modelos").mkdir(parents=True, exist_ok=True)
        with self._conectar() as c:
            c.executescript(ESQUEMA)

    def _conectar(self):
        conexao = sqlite3.connect(self.pasta / "ultron.db")
        conexao.row_factory = sqlite3.Row
        return closing(conexao)

    def _ler(self, sql: str, *valores) -> list[dict]:
        with self._conectar() as c:
            return [dict(linha) for linha in c.execute(sql, valores)]

    def _arquivo(self, versao: int) -> Path:
        return self.pasta / "modelos" / f"v{versao}.joblib"

    def campeao(self) -> dict | None:
        linhas = self._ler("SELECT * FROM modelos WHERE campeao = 1")
        if not linhas:
            return None
        return linhas[0] | {"modelos": joblib.load(self._arquivo(linhas[0]["versao"]))}

    def promover(self, modelos: dict, treinado_ate: str, erro: float) -> int:
        with self._conectar() as c, c:
            cursor = c.execute(
                "INSERT INTO modelos (treinado_ate, erro_referencia) VALUES (?, ?)", (treinado_ate, erro)
            )
            versao = cursor.lastrowid
            joblib.dump(modelos, self._arquivo(versao))  # salva o arquivo antes de trocar o campeão
            c.execute("UPDATE modelos SET campeao = (versao = ?)", (versao,))
        return versao

    def registrar(self, referencia: str, acao: str, motivo: str, detalhes: dict) -> None:
        with self._conectar() as c, c:
            c.execute(
                "INSERT INTO decisoes (referencia, acao, motivo, detalhes) VALUES (?, ?, ?, ?)",
                (referencia, acao, motivo, json.dumps(detalhes)),
            )

    def decisoes(self, limite: int = 30) -> list[dict]:
        linhas = self._ler("SELECT * FROM decisoes ORDER BY id DESC LIMIT ?", limite)
        return [linha | {"detalhes": json.loads(linha["detalhes"])} for linha in linhas]

    def salvar_previsoes(self, previsao, versao: int) -> None:
        linhas = [
            (sub, instante.isoformat(), float(mw), versao)
            for sub in previsao.columns
            for instante, mw in previsao[sub].items()
        ]
        with self._conectar() as c, c:
            c.executemany("INSERT OR REPLACE INTO previsoes VALUES (?, ?, ?, ?)", linhas)

    def previsoes(self, subsistema: str, desde: str) -> list[dict]:
        return self._ler(
            "SELECT instante, mw, versao FROM previsoes WHERE subsistema = ? AND instante >= ? "
            "ORDER BY instante",
            subsistema, desde,
        )
