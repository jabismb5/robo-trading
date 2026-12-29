"""Histórico em arquivos de texto dentro do repositório: cada gravação vira uma versão no GitHub
(isso já é o backup) e qualquer operação pode ser conferida."""
import csv
import json
import os

from .config import RAIZ

PASTA = RAIZ / "dados"


def ler_json(nome, padrao=None):
    f = PASTA / nome
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else padrao


def gravar_json(nome, obj, pasta=None):
    f = (pasta or PASTA) / nome
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(tmp, f)  # troca atômica: queda no meio não corrompe o arquivo


def ler_csv(nome):
    f = PASTA / nome
    if not f.exists():
        return []
    with f.open(encoding="utf-8", newline="") as h:
        return list(csv.DictReader(h))


def anexar_csv(nome, linhas, chave):
    """Acrescenta só o que ainda não existe (evita operação duplicada)."""
    if not linhas:
        return 0
    f = PASTA / nome
    vistos = {tuple(str(l[k]) for k in chave) for l in ler_csv(nome)}
    novas = [l for l in linhas if tuple(str(l[k]) for k in chave) not in vistos]
    if novas:
        PASTA.mkdir(exist_ok=True)
        cria = not f.exists()
        with f.open("a", encoding="utf-8", newline="") as h:
            w = csv.DictWriter(h, fieldnames=list(linhas[0]))
            if cria:
                w.writeheader()
            w.writerows(novas)
    return len(novas)
